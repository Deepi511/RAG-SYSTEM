const apiBase = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function getApiKey() {
  return sessionStorage.getItem("atlas_api_key") || "";
}

export function setApiKey(value) {
  if (value) sessionStorage.setItem("atlas_api_key", value);
  else sessionStorage.removeItem("atlas_api_key");
}

async function request(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const key = getApiKey();
  if (key) headers.set("x-api-key", key);
  if (options.body && !(options.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }

  let response;
  try {
    response = await fetch(`${apiBase}${path}`, {
      credentials: "include",
      ...options,
      headers,
    });
  } catch {
    throw new Error(
      "Cannot reach the API. Start the Python server on port 8000.",
    );
  }

  let body;
  if (response.ok && options.binary) return response.blob();
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const detail =
      typeof body?.detail === "string"
        ? body.detail
        : Array.isArray(body?.detail)
          ? body.detail
              .map((item) => item.msg.replace(/^Value error, /, ""))
              .join(" ")
          : `Request failed (${response.status})`;
    if (
      response.status === 401 &&
      !path.startsWith("/auth/") &&
      detail !== "Invalid API key"
    ) {
      window.dispatchEvent(new Event("atlas-session-expired"));
    }
    const error = new Error(detail);
    error.status = response.status;
    throw error;
  }
  return body;
}

export const getHealth = () => request("/health");
export const getCurrentUser = () => request("/auth/me");
export const login = (email, password) =>
  request("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
export const register = (email, password) =>
  request("/auth/register", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
export const logout = () => request("/auth/logout", { method: "POST" });
export const getSources = () => request("/sources");
export const downloadSource = (source) =>
  request(`/sources/download?source=${encodeURIComponent(source)}`, {
    binary: true,
  });
export const getSourceContent = (source, offset = 0) =>
  request(
    `/sources/content?source=${encodeURIComponent(source)}&offset=${offset}&limit=20`,
  );
export const askQuestion = (question) =>
  request("/query", { method: "POST", body: JSON.stringify({ question }) });
export const addWebSource = (url) =>
  request("/sources/url", { method: "POST", body: JSON.stringify({ url }) });
export const deleteSource = (source) =>
  request(`/sources?source=${encodeURIComponent(source)}`, {
    method: "DELETE",
  });
export function uploadFile(file) {
  const body = new FormData();
  body.append("file", file);
  return request("/sources/upload", { method: "POST", body });
}
