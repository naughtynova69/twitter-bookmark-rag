export default {
  async fetch(request, env) {
    return new Response(
      JSON.stringify({
        ok: true,
        worker: "jarvis-cron-orchestrator",
        schedules: ["*/30 * * * * (30-min reminder + bookmark sync)", "15 */2 * * * (6-agent 24/7 sweep)"],
      }),
      { headers: { "content-type": "application/json" } }
    );
  },

  async scheduled(event, env, ctx) {
    const repo = env.GITHUB_REPO || "naughtynova69/twitter-bookmark-rag";
    const ghHeaders = {
      Authorization: `Bearer ${env.GITHUB_PAT}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "Jarvis-Cloudflare-Cron/1.0",
      "Content-Type": "application/json",
    };

    const tasks = [];

    if (event.cron === "*/30 * * * *") {
      // 1. Exact-to-the-second 30-minute Jarvis reminder nudge via Vercel
      tasks.push(
        fetch("https://twitter-bookmark-rag.vercel.app/api/telegram?cron=nudge", {
          method: "GET",
          headers: { "User-Agent": "Jarvis-Cloudflare-Cron/1.0" },
        }).catch(() => {})
      );

      // 2. Dispatch GitHub Actions bookmark sync immediately (zero GitHub cron lag)
      if (env.GITHUB_PAT) {
        tasks.push(
          fetch(`https://api.github.com/repos/${repo}/actions/workflows/sync.yml/dispatches`, {
            method: "POST",
            headers: ghHeaders,
            body: JSON.stringify({ ref: "main", inputs: { mode: "sync" } }),
          }).catch(() => {})
        );
      }
    }

    if (event.cron === "15 */2 * * *") {
      // Dispatch all 6 Cloud Web Agents 24/7 continuously
      if (env.GITHUB_PAT) {
        tasks.push(
          fetch(`https://api.github.com/repos/${repo}/actions/workflows/scouts.yml/dispatches`, {
            method: "POST",
            headers: ghHeaders,
            body: JSON.stringify({ ref: "main", inputs: { agent: "all" } }),
          }).catch(() => {})
        );
      }
    }

    ctx.waitUntil(Promise.all(tasks));
  },
};
