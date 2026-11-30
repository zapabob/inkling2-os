//! Bridge-owned conversation history shared by the browser console and Strata.
//!
//! The OpenAI Chat Completions request carries the whole message array and no
//! conversation identifier. Both clients therefore send the same history on the
//! next turn. Keying a store by a stable fingerprint of the model and the first
//! user message lets the bridge recognise that history without requiring a
//! client-side change. An explicit `conversation_id` body field takes precedence
//! for clients that can send one.
//!
//! The store is deliberately small and bounded: this is a local loopback
//! convenience, not a multiuser service. Everything written here is plain text
//! that the operator can delete with a single file.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Keep the on-disk state predictable even if a client sends a very long chat.
pub const MAX_CONVERSATIONS: usize = 128;
pub const MAX_MESSAGES: usize = 512;
pub const MAX_MESSAGE_CHARS: usize = 32_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conversation {
    pub id: String,
    pub model: String,
    pub messages: Vec<StoredMessage>,
    pub updated_at: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversationStore {
    conversations: BTreeMap<String, Conversation>,
}

fn now_unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

/// IDs travel in URLs and JSON, so restrict them to an unambiguous ASCII subset.
pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Accept only the plain-text channels. Tool output and image parts are not
/// copied into the shared text history.
fn plain_messages(messages: &[Value]) -> Vec<StoredMessage> {
    let mut out = Vec::new();
    for value in messages {
        let Some(role) = value.get("role").and_then(Value::as_str) else {
            continue;
        };
        if role != "user" && role != "assistant" && role != "system" {
            continue;
        }
        let Some(content) = value.get("content").and_then(Value::as_str) else {
            continue;
        };
        if out.len() >= MAX_MESSAGES {
            break;
        }
        out.push(StoredMessage {
            role: role.to_owned(),
            content: content.chars().take(MAX_MESSAGE_CHARS).collect(),
        });
    }
    out
}

/// Compute the key from a raw Chat Completions message array.
pub fn fingerprint_from_values(model: &str, messages: &[Value]) -> String {
    fingerprint(model, &plain_messages(messages))
}

/// FNV-1a is stable across processes and needs no extra dependency. The first
/// user message identifies the thread; the model keeps two models from merging.
pub fn fingerprint(model: &str, messages: &[StoredMessage]) -> String {
    let first_user = messages
        .iter()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or_default();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in model
        .as_bytes()
        .iter()
        .copied()
        .chain([0])
        .chain(first_user.bytes().take(4096))
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("conv-{hash:016x}")
}

impl ConversationStore {
    /// Insert or reconcile a turn received from a client. A client that resends
    /// a longer history takes ownership of the thread; a shorter replay never
    /// truncates what the bridge already holds.
    pub fn upsert(&mut self, id: &str, model: &str, messages: &[Value]) -> Result<(), String> {
        if !valid_id(id) {
            return Err("conversation id must be 1-64 ASCII letters, digits, '_' or '-'".into());
        }
        let incoming = plain_messages(messages);
        let updated_at = now_unix_seconds();
        match self.conversations.get_mut(id) {
            Some(existing) => {
                let stored_is_prefix = existing.messages.len() <= incoming.len()
                    && existing
                        .messages
                        .iter()
                        .zip(incoming.iter())
                        .all(|(a, b)| a == b);
                if stored_is_prefix {
                    existing.messages = incoming;
                }
                existing.model = model.to_owned();
                existing.updated_at = updated_at;
            }
            None => {
                if self.conversations.len() >= MAX_CONVERSATIONS {
                    let oldest = self
                        .conversations
                        .iter()
                        .min_by_key(|(_, c)| c.updated_at)
                        .map(|(id, _)| id.clone());
                    if let Some(oldest) = oldest {
                        self.conversations.remove(&oldest);
                    }
                }
                self.conversations.insert(
                    id.to_owned(),
                    Conversation {
                        id: id.to_owned(),
                        model: model.to_owned(),
                        messages: incoming,
                        updated_at,
                    },
                );
            }
        }
        Ok(())
    }

    /// Append a completed reply. Called only after inference actually returns.
    pub fn append_reply(&mut self, id: &str, reply: &str) -> Result<(), String> {
        let conversation = self
            .conversations
            .get_mut(id)
            .ok_or_else(|| "conversation not found".to_owned())?;
        if conversation.messages.len() >= MAX_MESSAGES {
            conversation.messages.remove(0);
        }
        conversation.messages.push(StoredMessage {
            role: "assistant".to_owned(),
            content: reply.chars().take(MAX_MESSAGE_CHARS).collect(),
        });
        conversation.updated_at = now_unix_seconds();
        Ok(())
    }

    pub fn remove(&mut self, id: &str) -> bool {
        self.conversations.remove(id).is_some()
    }

    pub fn get(&self, id: &str) -> Option<Value> {
        let c = self.conversations.get(id)?;
        Some(json!({
            "id": c.id,
            "model": c.model,
            "updated_at": c.updated_at,
            "messages": c.messages.iter().map(|m| json!({"role":m.role,"content":m.content})).collect::<Vec<_>>(),
        }))
    }

    pub fn list(&self) -> Value {
        let mut items: Vec<&Conversation> = self.conversations.values().collect();
        items.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        Value::Array(
            items
                .into_iter()
                .map(|c| {
                    json!({
                        "id": c.id,
                        "model": c.model,
                        "messages": c.messages.len(),
                        "updated_at": c.updated_at,
                    })
                })
                .collect(),
        )
    }

    pub fn to_json(&self) -> Value {
        json!({
            "version": 1,
            "conversations": self.conversations.values().map(|c| json!({
                "id": c.id,
                "model": c.model,
                "updated_at": c.updated_at,
                "messages": c.messages.iter().map(|m| json!({"role":m.role,"content":m.content})).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })
    }

    /// Reject malformed or oversized records instead of trusting the file.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let Some(rows) = value.get("conversations").and_then(Value::as_array) else {
            return Err("missing conversations array".into());
        };
        let mut conversations = BTreeMap::new();
        for row in rows.iter().take(MAX_CONVERSATIONS) {
            let Some(id) = row.get("id").and_then(Value::as_str) else {
                continue;
            };
            if !valid_id(id) {
                continue;
            }
            let model = row.get("model").and_then(Value::as_str).unwrap_or_default();
            let updated_at = row
                .get("updated_at")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let messages = row
                .get("messages")
                .and_then(Value::as_array)
                .map(|items| plain_messages(items))
                .unwrap_or_default();
            conversations.insert(
                id.to_owned(),
                Conversation {
                    id: id.to_owned(),
                    model: model.to_owned(),
                    messages,
                    updated_at,
                },
            );
        }
        Ok(Self { conversations })
    }

    /// Atomic replace keeps a crash from leaving a half-written history.
    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        let text = self.to_json().to_string();
        let parent = path.parent().ok_or("conversation path has no parent")?;
        let tmp = parent.join(format!(
            ".conversations-{}-{}.tmp",
            std::process::id(),
            now_unix_seconds()
        ));
        fs::write(&tmp, text)
            .map_err(|e| format!("could not write conversation temp file: {e}"))?;
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("could not replace conversation file: {e}")
        })?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.try_exists().map_err(|e| e.to_string())? {
            return Ok(Self::default());
        }
        let bytes = fs::read(path).map_err(|e| format!("could not read conversation file: {e}"))?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("invalid conversation file: {e}"))?;
        Self::from_json(&value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn turn(role: &str, content: &str) -> Value {
        json!({"role":role,"content":content})
    }

    fn ok<T>(result: Result<T, String>) -> T {
        assert!(result.is_ok(), "unexpected error: {:?}", result.err());
        match result {
            Ok(value) => value,
            Err(_) => unreachable!(),
        }
    }

    fn some<T>(value: Option<T>) -> T {
        assert!(value.is_some());
        match value {
            Some(value) => value,
            None => unreachable!(),
        }
    }

    #[test]
    fn fingerprint_is_stable_and_model_scoped() {
        let messages = vec![
            StoredMessage {
                role: "user".into(),
                content: "2 + 2?".into(),
            },
            StoredMessage {
                role: "assistant".into(),
                content: "4".into(),
            },
        ];
        let a = fingerprint("sq-15", &messages);
        let b = fingerprint("sq-15", &messages);
        let c = fingerprint("sq-20", &messages);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.starts_with("conv-"));
    }

    #[test]
    fn explicit_id_is_validated() {
        assert!(valid_id("conv-abc_123"));
        assert!(!valid_id("../escape"));
        assert!(!valid_id(""));
    }

    #[test]
    fn replay_does_not_truncate_a_longer_stored_history() {
        let mut store = ConversationStore::default();
        let first = [turn("user", "hello")];
        ok(store.upsert("t1", "sq-15", &first));
        let second = [turn("user", "hello"), turn("assistant", "hi")];
        ok(store.upsert("t1", "sq-15", &second));
        ok(store.upsert("t1", "sq-15", &first));
        let saved = some(store.get("t1"));
        assert_eq!(saved["messages"].as_array().map_or(0, Vec::len), 2);
    }

    #[test]
    fn a_longer_history_reconciles_and_reply_is_appended() {
        let mut store = ConversationStore::default();
        let first = [turn("user", "one")];
        ok(store.upsert("t2", "sq-15", &first));
        let longer = [
            turn("user", "one"),
            turn("assistant", "a"),
            turn("user", "two"),
        ];
        ok(store.upsert("t2", "sq-15", &longer));
        ok(store.append_reply("t2", "b"));
        let saved = some(store.get("t2"));
        assert_eq!(saved["messages"].as_array().map_or(0, Vec::len), 4);
        assert_eq!(saved["messages"][3]["content"], json!("b"));
    }

    #[test]
    fn non_text_parts_are_dropped_and_message_count_is_bounded() {
        let mut store = ConversationStore::default();
        let mixed = [
            json!({"role":"user","content":[{"type":"text","text":"ignored"}]}),
            turn("user", "kept"),
        ];
        ok(store.upsert("t3", "sq-15", &mixed));
        let saved = some(store.get("t3"));
        assert_eq!(saved["messages"].as_array().map_or(0, Vec::len), 1);
    }

    #[test]
    fn json_round_trip_preserves_history() {
        let mut store = ConversationStore::default();
        ok(store.upsert("t4", "sq-15", &[turn("user", "persist me")]));
        let restored = ok(ConversationStore::from_json(&store.to_json()));
        assert_eq!(store, restored);
    }

    #[test]
    fn load_and_save_atomic_round_trip() {
        let mut store = ConversationStore::default();
        ok(store.upsert("t5", "sq-15", &[turn("user", "disk")]));
        let path = std::env::temp_dir().join(format!(
            "inkling2-conv-test-{}-{}.json",
            std::process::id(),
            now_unix_seconds()
        ));
        ok(store.save_atomic(&path));
        let restored = ok(ConversationStore::load(&path));
        ok(fs::remove_file(&path).map_err(|e| e.to_string()));
        assert_eq!(store, restored);
    }
}
