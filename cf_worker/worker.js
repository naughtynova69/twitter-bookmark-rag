async function isWorkflowCircuitOpen(repo, workflowFile, ghHeaders) {
  try {
    const r = await fetch(
      `https://api.github.com/repos/${repo}/actions/workflows/${workflowFile}/runs?per_page=3`,
      { headers: ghHeaders }
    );
    if (!r.ok) return false;
    const data = await r.json();
    const runs = data.workflow_runs || [];
    if (runs.length < 3) return false;
    // Open circuit if 3 consecutive runs failed AND latest run was < 110m ago
    // (automatically probes again after ~2h so recovery is completely hands-free)
    const allFailed = runs.every((x) => x.conclusion === "failure");
    if (!allFailed) return false;
    const latestMs = Date.parse(runs[0].created_at || "");
    const ageMin = Number.isFinite(latestMs) ? (Date.now() - latestMs) / 60000 : 999;
    return ageMin < 110;
  } catch {
    return false;
  }
}

async function safeDispatch(repo, workflowFile, inputs, ghHeaders) {
  const open = await isWorkflowCircuitOpen(repo, workflowFile, ghHeaders);
  if (open) {
    return { skipped: true, reason: "circuit_open_3_failures" };
  }
  const resp = await fetch(
    `https://api.github.com/repos/${repo}/actions/workflows/${workflowFile}/dispatches`,
    {
      method: "POST",
      headers: ghHeaders,
      body: JSON.stringify({ ref: "main", inputs }),
    }
  ).catch(() => null);
  return { skipped: false, status: resp ? resp.status : 0 };
}

export default {
  async fetch(request, env) {
    return new Response(
      JSON.stringify({
        ok: true,
        worker: "jarvis-cron-orchestrator",
        schedules: [
          "*/30 * * * * (30-min reminder + consolidated bookmark & timeline sync)",
          "15 */2 * * * (6-agent 24/7 sweep)",
        ],
        circuit_breaker: "3-strike auto-backoff (110m cooldown)",
      }),
      { headers: { "content-type": "application/json" } }
    );
  },

  async scheduled(event, env, ctx) {
    const repo = env.GITHUB_REPO || "naughtynova69/twitter-bookmark-rag";
    const ghHeaders = {
      Authorization: `Bearer ${env.GITHUB_PAT}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "Jarvis-Cloudflare-Cron/1.1",
      "Content-Type": "application/json",
    };

    const tasks = [];

    if (event.cron === "*/30 * * * *") {
      // 1. Exact-to-the-second 30-minute Jarvis reminder nudge via Vercel
      tasks.push(
        fetch("https://twitter-bookmark-rag.vercel.app/api/telegram?cron=nudge", {
          method: "GET",
          headers: { "User-Agent": "Jarvis-Cloudflare-Cron/1.1" },
        }).catch(() => {})
      );

      // 2. Dispatch consolidated bookmark + timeline sync (with 3-strike circuit breaker)
      if (env.GITHUB_PAT) {
        tasks.push(safeDispatch(repo, "sync.yml", { mode: "sync" }, ghHeaders));
      }
    }

    if (event.cron === "15 */2 * * *") {
      // Dispatch all 6 Cloud Web Agents 24/7 continuously (with 3-strike circuit breaker)
      if (env.GITHUB_PAT) {
        tasks.push(safeDispatch(repo, "scouts.yml", { agent: "all" }, ghHeaders));
      }
    }

    ctx.waitUntil(Promise.all(tasks));
  },
};
