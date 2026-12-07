    const $ = (id) => document.getElementById(id);

    // Theme switch
    $('btn-theme').addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem('inkling2.theme', next); } catch {}
    });

    // Mobile sidebar toggle
    $('btn-sidebar').addEventListener('click', () => {
      $('sidebar').classList.toggle('open');
    });

    // Segmented view switcher
    const tabs = Array.from(document.querySelectorAll('.seg-btn'));
    function showView(target) {
        if (!tabs.some(tab => tab.dataset.view === target)) return;
        tabs.forEach(tab => {
          tab.classList.toggle('active', tab.dataset.view === target);
          tab.setAttribute('aria-selected', String(tab.dataset.view === target));
        });
        document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === 'view-' + target));
        $('sidebar').classList.remove('open');
    }
    tabs.forEach((btn) => {
      btn.addEventListener('click', () => {
        showView(btn.dataset.view);
        history.replaceState(null, '', '#' + btn.dataset.view);
      });
    });
    window.addEventListener('hashchange', () => showView(location.hash.slice(1)));
    showView(location.hash.slice(1) || 'chat');

    let consoleToken = '';
    let localConsole = false;
    let usingUpstream = false;
    async function api(path, opts = {}) {
      const headers = new Headers(opts.headers);
      if (opts.body) headers.set('Content-Type', 'application/json');
      if (consoleToken) headers.set('Authorization', 'Bearer ' + consoleToken);
      let res;
      try {
        res = await fetch(path, { ...opts, headers, redirect: 'error', cache: 'no-store' });
      } catch {
        return { ok: false, status: 0, data: { error: 'Console connection lost' } };
      }
      const text = await res.text();
      try { return { ok: res.ok, status: res.status, data: JSON.parse(text) }; }
      catch { return { ok: res.ok, status: res.status, data: { raw: text } }; }
    }

    const accessDialog = $('access-dialog');
    $('btn-system-status').addEventListener('click', async () => {
      const [system, gpu, catalogue] = await Promise.all([api('/v1/engine/status'), api('/v1/gpu/info'), api('/v1/models')]);
      if (!system.ok) {
        $('chat-status').textContent = 'システムの状態を取得できませんでした。';
        return;
      }
      const state = system.data;
      const g = gpu.data;
      const modelCount = catalogue.ok ? catalogue.data.data.length : '取得失敗';
      const report = [
        'Inkling2 は ' + state.platform + ' で稼働中です。',
        g.available ? g.name + ' · VRAM ' + g.memory_used_mib + ' / ' + g.memory_total_mib + ' MiB 使用中' : 'GPU 情報を取得できませんでした。',
        '推論エンジン ' + state.state + (state.model ? ' · ' + state.model : '') + ' ／ 登録モデル ' + modelCount,
      ];
      appendMessage('assistant', report.join('\n'), null, 'OS テレメトリ · ' + new Date().toLocaleTimeString());
    });
    $('btn-access').addEventListener('click', () => {
      if (consoleToken) {
        consoleToken = '';
        location.reload();
        return;
      }
      accessDialog.showModal();
      $('access-token').focus();
    });
    $('access-cancel').addEventListener('click', () => accessDialog.close());
    accessDialog.addEventListener('close', () => { $('access-token').value = ''; });
    $('access-confirm').addEventListener('click', async () => {
      const btn = $('access-confirm');
      btn.disabled = true;
      consoleToken = $('access-token').value.trim();
      try {
        const result = await api('/v1/session');
        if (!result.ok) {
          consoleToken = '';
          $('access-status').textContent = 'The console credential was rejected.';
          return;
        }
        usingUpstream = result.data.upstream;
        $('btn-lora-step').disabled = !result.data.experimental_lora;
        $('btn-access').textContent = 'Lock';
        accessDialog.close();
        refreshHealthAndState();
        refreshGpu();
        refreshModels();
        loadFsDir('');
      } catch {
        consoleToken = '';
        $('access-status').textContent = 'The console service is unavailable.';
      } finally {
        btn.disabled = false;
      }
    });
    $('access-token').addEventListener('keydown', event => {
      if (event.key === 'Enter') $('access-confirm').click();
    });

    async function refreshHealthAndState() {
      try {
        const [h, mem, lora] = await Promise.all([
          api('/health'),
          api('/v1/memory/stats'),
          api('/v1/lora/stats'),
        ]);
        const pill = $('health-pill');
        if (h.ok && h.data.status === 'ok') {
          pill.classList.remove('offline');
          const needsToken = h.data.console_mode === 'locked';
          localConsole = h.data.console_mode === 'local';
          $('health-label').textContent = localConsole || consoleToken ? 'Console online' : needsToken ? 'Console locked' : 'Preview · access unconfigured';
          $('btn-access').hidden = !needsToken;
        } else {
          pill.classList.add('offline');
          $('health-label').textContent = 'Offline';
        }
        if (mem.ok) {
          const usedMib = (mem.data.serialized_bytes / (1024 * 1024)).toFixed(2);
          const capMib = (mem.data.budget_bytes / (1024 * 1024)).toFixed(0);
          const pct = Math.min(100, (mem.data.serialized_bytes / Math.max(1, mem.data.budget_bytes)) * 100);
          $('sb-mem-entries').textContent = mem.data.entries + ' entries';
          $('sb-mem-bytes').textContent = `${usedMib} / ${capMib} MiB`;
          $('sb-mem-bar').style.width = Math.max(2, pct) + '%';
        }
        if (lora.ok) {
          $('sb-lora-steps').textContent = 'step ' + lora.data.steps;
          $('lora-steps').textContent = lora.data.steps;
          $('lora-reward').textContent = Number(lora.data.cumulative_reward || 0).toFixed(4);
          $('lora-norms').textContent = `${Number(lora.data.norm_a || 0).toFixed(4)} / ${Number(lora.data.norm_b || 0).toFixed(4)}`;
        }
      } catch {
        $('health-pill').classList.add('offline');
        $('health-label').textContent = 'Offline';
      }
    }

    async function refreshGpu() {
      const r = await api('/v1/gpu/info');
      if (!r.ok || !r.data.available) {
        $('sb-other-gpus').hidden = true;
        $('sb-gpu-name').textContent = r.status === 401 ? 'Locked' : 'Unavailable';
        return;
      }
      const g = r.data;
      const shortName = (g.name || 'GPU').replace('NVIDIA GeForce ', '');
      const vramPct = Math.min(100, Math.round((g.memory_used_mib / Math.max(1, g.memory_total_mib)) * 100));
      $('sb-gpu-name').textContent = shortName;
      const others = (g.other_devices || []).map(name => name.replace('NVIDIA GeForce ', ''));
      $('sb-other-gpus').hidden = others.length === 0;
      $('sb-other-gpu-names').textContent = others.join(', ');
      $('sb-gpu-vram').textContent = `${g.memory_used_mib} / ${g.memory_total_mib} MiB`;
      $('sb-vram-bar').style.width = vramPct + '%';
      $('sb-gpu-util').textContent = `${g.utilization_gpu}% · ${g.temperature_c}°C`;
      $('sb-gpu-pwr').textContent = `${g.power_draw_w.toFixed(1)}W · ${g.clock_sm_mhz} MHz`;

      $('tc-vram-val').innerHTML = `${(g.memory_used_mib / 1024).toFixed(2)}<span class="metric-unit">/ ${(g.memory_total_mib / 1024).toFixed(1)} GiB</span>`;
      $('tc-vram-sub').textContent = `${shortName} · Driver ${g.driver_version}`;
      $('tc-temp-val').innerHTML = `${g.temperature_c}<span class="metric-unit">°C</span>`;
      $('tc-util-sub').textContent = `SM Utilization: ${g.utilization_gpu}%`;
      $('tc-pwr-val').innerHTML = `${g.power_draw_w.toFixed(1)}<span class="metric-unit">W</span>`;
      $('tc-clk-sub').textContent = `Limit ${g.power_limit_w.toFixed(0)}W · SM ${g.clock_sm_mhz} MHz`;
    }

    async function refreshModels() {
      const r = await api('/v1/models');
      const sel = $('model-select');
      const list = $('models-list');
      const selected = sel.value;
      if (!r.ok || !Array.isArray(r.data.data) || r.data.data.length === 0) {
        sel.replaceChildren(new Option(r.status === 401 ? 'Unlock to view models' : 'No local .strata found', ''));
        list.textContent = 'No .strata models discovered under INKLING2_MODELS_DIR.';
        return;
      }
      sel.innerHTML = '';
      list.innerHTML = '';
      r.data.data.forEach((m) => {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.dataset.outputLimit = String(m.max_output_tokens || 128);
        opt.textContent = m.id;
        sel.appendChild(opt);

        const gib = (m.bytes / (1024 ** 3)).toFixed(2);
        const div = document.createElement('div');
        div.className = 'list-item';
        div.innerHTML = `<div><strong>${escapeHtml(m.id)}</strong><div style="font-size:12px;color:var(--text-tertiary);">${escapeHtml(m.owned_by || 'SC117')}</div></div><span class="kv-val">${gib} GiB</span>`;
        list.appendChild(div);
      });
      if (r.data.data.some(model => model.id === selected)) sel.value = selected;
    }

    function escapeHtml(s) {
      return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    }

    // Chat
    function appendMessage(role, content, reasoning, meta) {
      const empty = $('chat-empty');
      if (empty) empty.style.display = 'none';
      const wrap = document.createElement('div');
      wrap.className = 'msg ' + role;

      if (reasoning) {
        const det = document.createElement('details');
        det.className = 'thinking';
        det.open = true;
        const sum = document.createElement('summary');
        sum.textContent = 'Reasoning Trace';
        const pre = document.createElement('pre');
        pre.textContent = reasoning;
        det.appendChild(sum);
        det.appendChild(pre);
        wrap.appendChild(det);
      }

      const bubble = document.createElement('div');
      bubble.className = 'msg-bubble';
      bubble.textContent = content || '(empty response)';
      wrap.appendChild(bubble);

      if (meta) {
        const m = document.createElement('div');
        m.className = 'msg-meta';
        m.textContent = meta;
        wrap.appendChild(m);
      }

      const sc = $('chat-scroll');
      sc.appendChild(wrap);
      sc.scrollTop = sc.scrollHeight;
    }

    let turns = [];
    let conversationModel = '';
    let conversationId = '';
    function newChat() {
      turns = [];
      conversationModel = $('model-select').value;
      conversationId = '';
      $('conv-id').value = '';
      $('conv-select').value = '';
      $('chat-scroll').querySelectorAll('.msg').forEach(node => node.remove());
      $('chat-empty').style.removeProperty('display');
      $('chat-status').textContent = '';
    }
    $('btn-new-chat').addEventListener('click', newChat);
    $('model-select').addEventListener('change', newChat);

    // The bridge persists every Chat Completions turn, including requests from
    // Strata. Opening an id here therefore resumes a conversation from either client.
    async function refreshConversations() {
      const r = await api('/v1/conversations');
      if (!r.ok || !Array.isArray(r.data.conversations)) return;
      const sel = $('conv-select');
      const keep = sel.value || conversationId;
      sel.replaceChildren();
      const fresh = document.createElement('option');
      fresh.value = '';
      fresh.textContent = '新しい会話';
      sel.appendChild(fresh);
      for (const c of r.data.conversations) {
        const opt = document.createElement('option');
        opt.value = c.id;
        opt.textContent = `${c.model || 'model'} · ${c.messages} turns`;
        sel.appendChild(opt);
      }
      sel.value = keep || '';
    }

    function renderStoredTurns(messages) {
      $('chat-scroll').querySelectorAll('.msg').forEach(node => node.remove());
      turns = [];
      for (const m of messages || []) {
        if (m.role !== 'user' && m.role !== 'assistant') continue;
        appendMessage(m.role, m.content, null, null);
        turns.push({ role: m.role, content: m.content });
      }
      $('chat-empty').style.display = 'none';
    }

    async function openConversation(explicitId) {
      const target = (explicitId || $('conv-id').value || $('conv-select').value).trim();
      if (!target) return;
      const r = await api('/v1/conversations/' + encodeURIComponent(target));
      if (!r.ok) {
        $('chat-status').textContent = '会話を読み込めませんでした。';
        return;
      }
      conversationId = target;
      $('conv-id').value = target;
      $('conv-select').value = target;
      renderStoredTurns(r.data.messages);
      if (r.data.model && Array.from($('model-select').options).some(o => o.value === r.data.model)) {
        $('model-select').value = r.data.model;
        conversationModel = r.data.model;
      }
      $('chat-status').textContent = `会話 ${target} を開きました`;
    }

    $('btn-conv-open').addEventListener('click', () => openConversation());
    $('conv-select').addEventListener('change', () => openConversation($('conv-select').value));
    $('btn-conv-delete').addEventListener('click', async () => {
      const id = ($('conv-id').value || $('conv-select').value).trim();
      if (!id) return;
      const r = await api('/v1/conversations/' + encodeURIComponent(id), { method: 'DELETE' });
      if (!r.ok) {
        $('chat-status').textContent = '会話を削除できませんでした。';
        return;
      }
      if (conversationId === id) newChat();
      await refreshConversations();
      $('chat-status').textContent = `会話 ${id} を削除しました`;
    });

    async function sendChat(textOverride) {
      const input = $('chat-input');
      const text = (textOverride ?? input.value).trim();
      if (!text || $('btn-send').disabled) return;
      if (!localConsole && !consoleToken) { accessDialog.showModal(); return; }

      const selectedOutput = Number($('opt-max-tokens').value);
      const outputLimit = Number($('model-select').selectedOptions[0]?.dataset.outputLimit || 128);
      if (!usingUpstream && selectedOutput > outputLimit) {
        $('chat-status').textContent = `This model supports up to ${outputLimit} output tokens.`;
        return;
      }
      if (!textOverride) input.value = '';
      if (conversationModel !== $('model-select').value) newChat();
      appendMessage('user', text, null, null);

      const btn = $('btn-send');
      btn.disabled = true;
      $('btn-new-chat').disabled = true;
      $('model-select').disabled = true;
      const messages = [...turns, { role: 'user', content: text }];
      const t0 = performance.now();
      $('chat-status').textContent = 'Waiting for inference…';

      try {
        const res = await api('/v1/chat/completions', {
          method: 'POST',
          body: JSON.stringify({
            model: $('model-select').value,
            messages,
            ...(conversationId && !usingUpstream ? {conversation_id: conversationId} : {}),
            ...(!usingUpstream ? {remember: $('opt-remember').checked} : {}),
            ...(!usingUpstream ? {desktop_keepalive: true} : {}),
            ...(!usingUpstream && $('opt-context').value !== 'auto'
              ? {context_length: Number($('opt-context').value)} : {}),
            ...(selectedOutput || usingUpstream ? { max_tokens: selectedOutput || 32 } : {}),
            reasoning_effort: $('opt-effort').value,
          }),
        });
        const dt = ((performance.now() - t0) / 1000).toFixed(2);
        if (res.ok && res.data.choices && res.data.choices[0]) {
          const msg = res.data.choices[0].message || {};
          if (typeof msg.content === 'string') turns = [...messages, {role: 'assistant', content: msg.content}];
          if (res.data.conversation_id) {
            conversationId = res.data.conversation_id;
            $('conv-id').value = conversationId;
            refreshConversations();
          }
          const usage = res.data.usage;
          const meta = usage
            ? `${dt}s · prompt ${usage.prompt_tokens || 0} / comp ${usage.completion_tokens || 0} tok`
            : `${dt}s · ${res.data.model || 'Inkling-2-Mini'}`;
          appendMessage('assistant', msg.content || '(reasoning only — increase max_tokens)', msg.reasoning_content || null, meta);
          $('chat-status').textContent = `Done in ${dt}s`;
        } else {
          appendMessage('assistant', res.data.error || 'The request failed.', null, res.data.status || `HTTP ${res.status}`);
          $('chat-status').textContent = 'Request failed';
        }
      } catch (e) {
        appendMessage('assistant', 'Network error: ' + e.message, null, null);
        $('chat-status').textContent = 'Disconnected';
      } finally {
        btn.disabled = false;
        $('btn-new-chat').disabled = false;
        $('model-select').disabled = false;
        refreshHealthAndState();
      }
    }

    $('btn-send').addEventListener('click', () => sendChat());
    $('chat-input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendChat();
      }
    });
    document.querySelectorAll('.chip[data-prompt]').forEach((c) => {
      c.addEventListener('click', () => sendChat(c.dataset.prompt));
    });

    // Tensor Core Bench
    $('btn-refresh-gpu').addEventListener('click', refreshGpu);
    const unloadBtn = $('btn-unload-gpu');
    if (unloadBtn) {
      unloadBtn.addEventListener('click', async () => {
        unloadBtn.disabled = true;
        $('chat-status').textContent = 'GPU VRAM を解放中…';
        try {
          const r = await api('/v1/engine/unload', { method: 'POST', body: '{}' });
          if (r.ok) {
            $('chat-status').textContent = r.data.released
              ? 'GPU VRAM を解放しました (idle)'
              : '推論エンジンはすでに待機状態です';
          } else {
            $('chat-status').textContent = r.data.error || 'GPU 解放に失敗しました';
          }
        } finally {
          unloadBtn.disabled = false;
          setTimeout(refreshGpu, 350);
        }
      });
    }
    $('btn-run-tc').addEventListener('click', async () => {
      const btn = $('btn-run-tc');
      btn.disabled = true;
      $('tc-log').textContent = 'Running CUDA 13.5 sm_120a Tensor Core benchmark (BF16 / INT8 / NVFP4)…';
      try {
        const r = await api('/v1/gpu/bench-tc', { method: 'POST', body: '{}' });
        if (r.ok) {
          const bf16 = Number(r.data.bf16_tflops || 0);
          const int8 = Number(r.data.int8_tops || 0);
          const nvfp4 = Number(r.data.nvfp4_tflops || 0);
          const peak = Math.max(bf16, int8, nvfp4, 1);
          $('val-bf16').textContent = bf16 > 0 ? `${bf16.toFixed(2)} TFLOPS` : '—';
          $('val-int8').textContent = int8 > 0 ? `${int8.toFixed(2)} TOPS` : '—';
          $('val-nvfp4').textContent = nvfp4 > 0 ? `${nvfp4.toFixed(2)} TFLOPS` : '—';
          $('bar-bf16').style.width = `${Math.round((bf16 / peak) * 100)}%`;
          $('bar-int8').style.width = `${Math.round((int8 / peak) * 100)}%`;
          $('bar-nvfp4').style.width = `${Math.round((nvfp4 / peak) * 100)}%`;
          $('tc-log').textContent = r.data.log || r.data.result || JSON.stringify(r.data, null, 2);
        } else {
          $('tc-log').textContent = 'Benchmark error: ' + JSON.stringify(r.data);
        }
      } finally {
        btn.disabled = false;
        refreshGpu();
      }
    });

    // Memory45 & LoRA
    $('btn-refresh-mem').addEventListener('click', refreshHealthAndState);
    $('btn-mem-add').addEventListener('click', async () => {
      const text = $('mem-add-text').value.trim();
      if (!text) return;
      const importance = parseFloat($('mem-add-imp').value) || 0.85;
      const r = await api('/v1/memory/add', { method: 'POST', body: JSON.stringify({ text, importance }) });
      if (r.ok) {
        $('mem-add-text').value = '';
        refreshHealthAndState();
      }
    });
    $('btn-mem-recall').addEventListener('click', async () => {
      const query = $('mem-recall-q').value.trim();
      const r = await api('/v1/memory/recall', { method: 'POST', body: JSON.stringify({ query }) });
      const box = $('mem-hits');
      if (!r.ok || !Array.isArray(r.data.hits) || r.data.hits.length === 0) {
        box.innerHTML = '<div class="kv-label">No matching memories found.</div>';
        return;
      }
      box.innerHTML = r.data.hits.map((h) =>
        `<div class="list-item"><div><div>${escapeHtml(h.text)}</div><div style="font-size:11.5px;color:var(--text-tertiary);font-family:var(--font-mono);">id=${h.id} · imp=${h.importance} · str=${h.strength}</div></div></div>`
      ).join('');
    });
    $('btn-lora-step').addEventListener('click', async () => {
      const text = $('lora-text').value.trim() || 'positive reinforcement';
      const reward = parseFloat($('lora-r').value) || 0.5;
      await api('/v1/lora/reinforce', { method: 'POST', body: JSON.stringify({ text, reward }) });
      $('lora-text').value = '';
      refreshHealthAndState();
    });
    $('btn-lora-rollback').addEventListener('click', async () => {
      await api('/v1/lora/rollback', { method: 'POST', body: '{}' });
      refreshHealthAndState();
    });
    let voiceUrl;
    $('btn-voice-say').addEventListener('click', async () => {
      const text = $('voice-text').value.trim();
      if (!text) return;
      $('voice-status').textContent = 'Synthesizing…';
      const button = $('btn-voice-say');
      const audio = $('voice-audio');
      button.disabled = true;
      audio.pause();
      try {
        const headers = { 'Content-Type': 'application/json' };
        if (consoleToken) headers.Authorization = 'Bearer ' + consoleToken;
        const response = await fetch('/v1/voice/say', { method: 'POST', headers,
          redirect: 'error', body: JSON.stringify({ text, playback: true }) });
        if (!response.ok) throw new Error((await response.json()).error || 'Speech synthesis failed');
        const clip = await response.blob();
        if (clip.type !== 'audio/wav') throw new Error('The bridge did not return audio.');
        if (voiceUrl) URL.revokeObjectURL(voiceUrl);
        voiceUrl = URL.createObjectURL(clip);
        audio.src = voiceUrl;
        audio.hidden = false;
        $('voice-status').textContent = '読み上げ音声を生成しました。';
        try { await audio.play(); }
        catch { $('voice-status').textContent = '再生ボタンを押してください。'; }
      } catch (error) {
        $('voice-status').textContent = '読み上げに失敗しました。 ' + error.message;
      } finally {
        button.disabled = false;
      }
    });
    $('btn-refresh-models').addEventListener('click', refreshModels);

    // Hardened Finder FS
    let fsCurrentPath = '';
    let fsRequest = 0;
    let previewRequest = 0;
    async function loadFsDir(relPath = '') {
      const request = ++fsRequest;
      previewRequest++;
      $('fs-preview').textContent = 'Select a text file to preview.';
      $('fs-meta').textContent = '';
      fsCurrentPath = relPath;
      const root = $('fs-root').value;
      $('fs-breadcrumb').textContent = '/' + relPath;
      const r = await api('/v1/fs/list', { method: 'POST', body: JSON.stringify({ root, path: relPath }) });
      if (request !== fsRequest) return;
      const box = $('fs-list');
      if (!r.ok) {
        box.innerHTML = `<div class="kv-label" style="color:var(--danger);">${escapeHtml(r.data.error || 'Access denied')}</div>`;
        return;
      }
      if (!r.data.entries || r.data.entries.length === 0) {
        box.innerHTML = '<div class="kv-label">(empty directory)</div>';
        return;
      }
      box.innerHTML = '';
      r.data.entries.forEach((e) => {
        const item = document.createElement('button');
        item.type = 'button';
        item.disabled = e.blocked;
        item.className = 'list-item btn-secondary';
        item.style.width = '100%';
        item.style.cursor = e.blocked ? 'not-allowed' : 'pointer';
        const icon = e.is_dir ? '📁' : (e.blocked ? '🔒' : '📄');
        const sz = e.is_dir ? 'DIR' : (e.blocked ? 'BLOCKED' : `${e.size} B`);
        item.innerHTML = `<span>${icon} ${escapeHtml(e.name)}</span><span class="kv-val">${sz}</span>`;
        if (!e.blocked) {
          item.addEventListener('click', () => {
            const next = fsCurrentPath ? `${fsCurrentPath}/${e.name}` : e.name;
            if (e.is_dir) loadFsDir(next);
            else readFsFile(next);
          });
        }
        box.appendChild(item);
      });
    }

    async function readFsFile(relPath) {
      const request = ++previewRequest;
      const root = $('fs-root').value;
      $('fs-preview').textContent = 'Reading safely…';
      const r = await api('/v1/fs/read', { method: 'POST', body: JSON.stringify({ root, path: relPath }) });
      if (request !== previewRequest) return;
      if (!r.ok) {
        $('fs-meta').textContent = 'BLOCKED';
        $('fs-preview').textContent = r.data.error || 'Read denied by policy';
        return;
      }
      $('fs-meta').textContent = `${r.data.size} B · FNV64:${r.data.fnv64}${r.data.truncated ? ' (64 KiB cap)' : ''}`;
      $('fs-preview').textContent = r.data.content;
    }

    $('fs-root').addEventListener('change', () => loadFsDir(''));
    $('btn-fs-refresh').addEventListener('click', () => loadFsDir(fsCurrentPath));
    $('btn-fs-up').addEventListener('click', () => {
      if (!fsCurrentPath) return;
      const parts = fsCurrentPath.split('/').filter(Boolean);
      parts.pop();
      loadFsDir(parts.join('/'));
    });

    // Hardened Browser
    let browserRequest = 0;
    const browserPage = $('browser-page');
    const browserBody = $('browser-body');
    const browserResults = $('browser-results');
    const linkPrefix = '#inkling-page-';
    const readerMarkup = '<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; form-action \'none\'; base-uri \'none\'"><style>body{font:16px/1.65 system-ui;color:#162234;margin:32px auto;padding:0 22px;max-width:820px;overflow-wrap:anywhere}a{color:#155fb8}pre{white-space:pre-wrap}table{border-collapse:collapse}td,th{padding:.4em;border:1px solid #d4dbe4}</style>';

    browserPage.addEventListener('load', () => {
      browserPage.contentDocument?.addEventListener('click', event => {
        const link = event.target.closest?.('a');
        if (!link) return;
        event.preventDefault();
        const href = link.getAttribute('href');
        if (href?.startsWith(linkPrefix)) fetchHardenedUrl(decodeURIComponent(href.slice(linkPrefix.length)));
      });
    });

    function resetBrowser(title, message) {
      browserPage.hidden = true;
      browserPage.removeAttribute('srcdoc');
      browserResults.hidden = true;
      browserResults.replaceChildren();
      browserBody.hidden = false;
      browserBody.textContent = message;
      $('browser-title').textContent = title;
      $('browser-meta').textContent = '';
    }

    async function fetchHardenedUrl(urlOverride) {
      const url = (urlOverride ?? $('browser-url').value).trim();
      if (!url) return;
      const request = ++browserRequest;
      $('browser-url').value = url;
      resetBrowser('Opening page…', 'Connecting through Inkling2.');
      const r = await api('/v1/net/fetch', { method: 'POST', body: JSON.stringify({ url }) });
      if (request !== browserRequest) return;
      if (!r.ok) {
        $('browser-title').textContent = 'Page unavailable';
        $('browser-meta').textContent = `HTTP ${r.status}`;
        browserBody.textContent = r.data.error || 'Could not open this page.';
        return;
      }
      $('browser-url').value = r.data.url;
      $('browser-title').textContent = r.data.title || url;
      $('browser-meta').textContent = `TLS ${r.data.tls} · ${r.data.bytes} B`;
      if (r.data.html) {
        browserPage.srcdoc = readerMarkup + r.data.html;
        browserBody.hidden = true;
        browserPage.hidden = false;
      } else {
        browserBody.textContent = r.data.text || 'This page has no readable text.';
      }
    }

    async function searchWeb() {
      const query = $('browser-url').value.trim();
      if (!query) return;
      const request = ++browserRequest;
      resetBrowser('Searching…', 'Waiting for RustXNG.');
      const r = await api('/v1/net/search', { method: 'POST', body: JSON.stringify({ query }) });
      if (request !== browserRequest) return;
      if (!r.ok) {
        resetBrowser('Search unavailable', r.data.error || 'Could not search the web.');
        return;
      }
      $('browser-title').textContent = 'Web search';
      $('browser-meta').textContent = 'RustXNG';
      for (const result of r.data.results) {
        const item = document.createElement('li');
        const button = document.createElement('button');
        const snippet = document.createElement('p');
        button.type = 'button';
        button.className = 'chip';
        button.textContent = result.title;
        button.title = result.url;
        button.addEventListener('click', () => fetchHardenedUrl(result.url));
        snippet.textContent = result.snippet || result.url;
        item.append(button, snippet);
        browserResults.append(item);
      }
      browserBody.hidden = r.data.results.length > 0;
      browserBody.textContent = 'No results with a public HTTPS address.';
      browserResults.hidden = r.data.results.length === 0;
    }

    $('btn-browser-go').addEventListener('click', () => fetchHardenedUrl());
    $('btn-browser-search').addEventListener('click', searchWeb);
    $('browser-url').addEventListener('keydown', (e) => {
      if (e.key !== 'Enter') return;
      if (/^https?:\/\//i.test(e.target.value.trim())) fetchHardenedUrl();
      else searchWeb();
    });
    document.querySelectorAll('.browser-quick').forEach((b) => {
      b.addEventListener('click', () => fetchHardenedUrl(b.dataset.url));
    });

    // Boot
    $('sb-endpoint').textContent = location.host;
    api('/v1/session').then(result => {
      if (!result.ok) return;
      usingUpstream = result.data.upstream;
      $('btn-lora-step').disabled = !result.data.experimental_lora;
    });
    refreshHealthAndState();
    refreshGpu();
    refreshModels();
    loadFsDir('');
    refreshConversations();
    setInterval(refreshGpu, 5000);
    setInterval(refreshHealthAndState, 10000);
