//! Task scheduler with task-ID deduplication (prevents duplicate Hermes/Inkling2 execution).

use std::collections::{hash_map::Entry, HashMap};

/// Lifecycle state of a scheduled autonomous task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskStatus {
    Queued,
    Running,
    Completed,
    Cancelled,
    AwaitingApproval,
    Failed(String),
}

/// Summary metadata for a tracked task.
#[derive(Debug, Clone)]
pub struct TaskRecord {
    pub task_id: String,
    pub goal: String,
    pub owner: String,
    pub status: TaskStatus,
    pub tool_calls_used: usize,
}

/// Deduplicating task registry and cancellation switchboard.
#[derive(Debug, Default)]
pub struct TaskScheduler {
    tasks: HashMap<String, TaskRecord>,
    global_stop: bool,
    /// Sorted key order cached between mutations; `list()` is read-mostly.
    order_cache: Vec<String>,
    order_dirty: bool,
}

impl TaskScheduler {
    /// Submit a task with explicit `task_id` and `owner` (`inkling2` or `hermes`).
    /// Rejects duplicate task IDs and rejects new tasks when global stop is active.
    pub fn submit(
        &mut self,
        task_id: impl Into<String>,
        goal: impl Into<String>,
        owner: impl Into<String>,
    ) -> Result<&TaskRecord, String> {
        if self.global_stop {
            return Err("agent scheduler is stopped; no new tasks accepted".to_string());
        }
        let id = task_id.into();
        if id.trim().is_empty() || id.len() > 128 {
            return Err("invalid task_id".to_string());
        }
        let goal = goal.into();
        let owner = owner.into();
        if goal.len() > 8192 || owner.len() > 128 {
            return Err("task goal or owner exceeds its size limit".to_string());
        }
        if self.tasks.len() >= 4096 {
            return Err(
                "task registry is full; restart after retaining required audit records".to_string(),
            );
        }
        // The registry keeps every record for audit, so the map itself is the
        // deduplication set; a separate HashSet duplicated hashes and clones.
        let record = match self.tasks.entry(id.clone()) {
            Entry::Occupied(_) => {
                return Err(format!(
                    "duplicate task_id '{id}' rejected to prevent double execution"
                ))
            }
            Entry::Vacant(entry) => entry.insert(TaskRecord {
                task_id: id,
                goal,
                owner,
                status: TaskStatus::Queued,
                tool_calls_used: 0,
            }),
        };
        self.order_dirty = true;
        Ok(record)
    }

    pub fn set_status(&mut self, task_id: &str, status: TaskStatus) {
        if let Some(t) = self.tasks.get_mut(task_id) {
            t.status = status;
        }
    }

    pub fn cancel_task(&mut self, task_id: &str) -> bool {
        if let Some(t) = self.tasks.get_mut(task_id) {
            t.status = TaskStatus::Cancelled;
            return true;
        }
        false
    }

    /// Issue a global stop order: cancels queued/running tasks and blocks new submissions.
    pub fn stop_all(&mut self) {
        self.global_stop = true;
        for t in self.tasks.values_mut() {
            if matches!(
                t.status,
                TaskStatus::Queued | TaskStatus::Running | TaskStatus::AwaitingApproval
            ) {
                t.status = TaskStatus::Cancelled;
            }
        }
    }

    pub fn resume(&mut self) {
        self.global_stop = false;
    }

    pub fn is_stopped(&self) -> bool {
        self.global_stop
    }

    pub fn list(&mut self) -> Vec<&TaskRecord> {
        if self.order_dirty {
            self.order_cache = self.tasks.keys().cloned().collect();
            self.order_cache.sort();
            self.order_dirty = false;
        }
        self.order_cache
            .iter()
            .filter_map(|id| self.tasks.get(id))
            .collect()
    }

    pub fn get(&self, task_id: &str) -> Option<&TaskRecord> {
        self.tasks.get(task_id)
    }
}

#[cfg(test)]
mod tests {
    use super::{TaskScheduler, TaskStatus};

    #[test]
    fn duplicate_ids_are_rejected_even_after_cancellation() {
        let mut scheduler = TaskScheduler::default();
        assert!(scheduler.submit("a", "goal", "inkling2").is_ok());
        assert!(scheduler.cancel_task("a"));
        assert!(scheduler.submit("a", "goal", "inkling2").is_err());
    }

    #[test]
    fn list_returns_sorted_records_after_mutations() {
        let mut scheduler = TaskScheduler::default();
        for id in ["c", "a", "b"] {
            assert!(scheduler.submit(id, "goal", "hermes").is_ok());
        }
        let ids: Vec<&str> = scheduler.list().iter().map(|t| t.task_id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "c"]);
        scheduler.set_status("b", TaskStatus::Running);
        let ids: Vec<&str> = scheduler.list().iter().map(|t| t.task_id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "c"]);
    }

    #[test]
    fn global_stop_blocks_new_tasks_and_cancels_active_ones() {
        let mut scheduler = TaskScheduler::default();
        assert!(scheduler.submit("x", "goal", "inkling2").is_ok());
        scheduler.stop_all();
        assert!(scheduler.is_stopped());
        assert_eq!(scheduler.get("x").map(|t| &t.status), Some(&TaskStatus::Cancelled));
        assert!(scheduler.submit("y", "goal", "inkling2").is_err());
        scheduler.resume();
        assert!(scheduler.submit("y", "goal", "inkling2").is_ok());
    }
}
