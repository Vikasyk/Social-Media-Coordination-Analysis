// Calls to the Python analysis API. In development Vite forwards /api to :8000.
const BASE = (import.meta.env && import.meta.env.VITE_API_URL) || "";

async function call(path, options) {
  let res;
  try {
    res = await fetch(BASE + path, options);
  } catch {
    throw new Error(
      "Can't reach the analysis service. Check that the server is running and try again."
    );
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body.detail) detail = body.detail;
    } catch {
      /* keep status text */
    }
    throw new Error(detail);
  }
  return res.json();
}

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const getStatus = () => call("/api/status");
export const analyzeSynthetic = (preset, topic, seed) =>
  call("/api/analyze/synthetic", json({ preset, topic, seed: Number(seed) }));
export const analyzeFolder = (path) => call("/api/analyze/folder", json({ path }));
export function analyzeUpload(posts, accounts) {
  const form = new FormData();
  form.append("posts", posts);
  if (accounts) form.append("accounts", accounts);
  return call("/api/analyze/upload", { method: "POST", body: form });
}
