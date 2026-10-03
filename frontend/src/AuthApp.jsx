import { useEffect, useState } from "react";
import { BookOpen, Check, Eye, EyeOff, ShieldCheck } from "lucide-react";
import App from "./App.jsx";
import { getCurrentUser, login, register, logout } from "./api.js";

const rules = [
  ["8–128 characters", (value) => value.length >= 8 && value.length <= 128],
  ["An uppercase letter (A–Z)", (value) => /[A-Z]/.test(value)],
  ["A lowercase letter (a–z)", (value) => /[a-z]/.test(value)],
  ["A number (0–9)", (value) => /[0-9]/.test(value)],
  [
    "A special character, such as ! @ # $",
    (value) => /[!"#$%&'()*+,\-./:;<=>?@[\]\\^_`{|}~]/.test(value),
  ],
  ["No spaces", (value) => value.length > 0 && !/\s/.test(value)],
];

function clearWorkspaceSession() {
  sessionStorage.removeItem("atlas_messages");
  sessionStorage.removeItem("atlas_activity");
}

function AuthForm({ onAuthenticated }) {
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const creating = mode === "register";
  const passwordValid = rules.every(([, check]) => check(password));

  function changeMode(next) {
    setMode(next);
    setPassword("");
    setConfirm("");
    setError("");
    setMessage("");
  }

  async function submit(event) {
    event.preventDefault();
    setError("");
    if (creating && !passwordValid) {
      setError("Please meet all password requirements.");
      return;
    }
    if (creating && password !== confirm) {
      setError("Passwords do not match.");
      return;
    }
    setBusy(true);
    try {
      const result = await (creating ? register : login)(
        email.trim(),
        password,
      );
      if (result.confirmation_required) {
        changeMode("login");
        setMessage(result.message);
        return;
      }
      clearWorkspaceSession();
      onAuthenticated(result.user);
    } catch (error) {
      setError(error.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="auth-page">
      <section className="auth-intro">
        <div className="auth-brand">
          <BookOpen size={28} /> Atlas
        </div>
        <div>
          <span className="auth-eyebrow">YOUR DOCUMENT WORKSPACE</span>
          <h1>
            Your documents.
            <br />
            Clearer answers.
          </h1>
          <p>
            Find answers, compare ideas, and follow every citation back to its
            source.
          </p>
        </div>
        <span className="auth-trust">
          <ShieldCheck size={18} /> Sign in to access your workspace
        </span>
      </section>
      <section className="auth-panel">
        <div className="auth-card">
          <div className="auth-tabs" aria-label="Account access">
            <button
              type="button"
              className={!creating ? "active" : ""}
              disabled={busy}
              onClick={() => changeMode("login")}
            >
              Log in
            </button>
            <button
              type="button"
              className={creating ? "active" : ""}
              disabled={busy}
              onClick={() => changeMode("register")}
            >
              Sign up
            </button>
          </div>
          <h2>{creating ? "Create your account" : "Welcome back"}</h2>
          <p>
            {creating
              ? "Enter your email and choose a strong password."
              : "Log in with your email and password."}
          </p>
          <form onSubmit={submit}>
            <label htmlFor="auth-email">Email address</label>
            <input
              id="auth-email"
              type="email"
              autoComplete="email"
              required
              maxLength={254}
              placeholder="you@example.com"
              value={email}
              disabled={busy}
              onChange={(event) => setEmail(event.target.value)}
            />
            <label htmlFor="auth-password">Password</label>
            <div className="auth-password">
              <input
                id="auth-password"
                type={showPassword ? "text" : "password"}
                autoComplete={creating ? "new-password" : "current-password"}
                required
                minLength={creating ? 8 : 1}
                maxLength={128}
                value={password}
                disabled={busy}
                onChange={(event) => setPassword(event.target.value)}
                aria-describedby={creating ? "password-rules" : undefined}
              />
              <button
                type="button"
                aria-label={showPassword ? "Hide password" : "Show password"}
                aria-pressed={showPassword}
                onClick={() => setShowPassword(!showPassword)}
              >
                {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
              </button>
            </div>
            {creating && (
              <>
                <ul className="auth-rules" id="password-rules">
                  {rules.map(([label, check]) => (
                    <li key={label} className={check(password) ? "met" : ""}>
                      <Check size={14} aria-hidden="true" />
                      {label}
                    </li>
                  ))}
                </ul>
                <label htmlFor="auth-confirm">Confirm password</label>
                <input
                  id="auth-confirm"
                  type={showPassword ? "text" : "password"}
                  autoComplete="new-password"
                  required
                  maxLength={128}
                  value={confirm}
                  disabled={busy}
                  onChange={(event) => setConfirm(event.target.value)}
                />
              </>
            )}
            {message && (
              <div className="auth-message" role="status">
                {message}
              </div>
            )}
            {error && (
              <div className="auth-error" role="alert">
                {error}
              </div>
            )}
            <button className="auth-submit" type="submit" disabled={busy}>
              {busy ? "Please wait…" : creating ? "Create account" : "Log in"}
            </button>
          </form>
          <p className="auth-switch">
            {creating ? "Already have an account?" : "New to Atlas?"}{" "}
            <button
              type="button"
              disabled={busy}
              onClick={() => changeMode(creating ? "login" : "register")}
            >
              {creating ? "Log in" : "Create an account"}
            </button>
          </p>
        </div>
      </section>
    </main>
  );
}

export default function AuthApp() {
  const [user, setUser] = useState(null);
  const [checking, setChecking] = useState(true);
  const [error, setError] = useState("");
  const [loggingOut, setLoggingOut] = useState(false);

  useEffect(() => {
    let active = true;
    // Email confirmation redirects can contain tokens. Discard these fragments;
    // the login form starts a session using backend cookies instead.
    const confirmation = new URLSearchParams(window.location.hash.slice(1));
    if (confirmation.has("access_token") || confirmation.has("error")) {
      window.history.replaceState(
        null,
        "",
        window.location.pathname + window.location.search,
      );
    }
    getCurrentUser()
      .then((result) => {
        if (active) setUser(result.user);
      })
      .catch((error) => {
        if (active && error.status !== 401) setError(error.message);
      })
      .finally(() => {
        if (active) setChecking(false);
      });
    const expired = () => {
      clearWorkspaceSession();
      setUser(null);
    };
    window.addEventListener("atlas-session-expired", expired);
    return () => {
      active = false;
      window.removeEventListener("atlas-session-expired", expired);
    };
  }, []);

  async function signOut() {
    setLoggingOut(true);
    setError("");
    try {
      await logout();
      clearWorkspaceSession();
      setUser(null);
    } catch (error) {
      setError(error.message);
    } finally {
      setLoggingOut(false);
    }
  }

  if (checking)
    return (
      <div className="auth-loading" role="status">
        Checking your session…
      </div>
    );
  return (
    <>
      {error && (
        <div className="auth-global-error" role="alert">
          {error}
          <button onClick={() => setError("")} aria-label="Dismiss error">
            ×
          </button>
        </div>
      )}
      {user ? (
        <App
          key={user.id}
          user={user}
          onLogout={signOut}
          loggingOut={loggingOut}
        />
      ) : (
        <AuthForm
          onAuthenticated={(user) => {
            setError("");
            setUser(user);
          }}
        />
      )}
    </>
  );
}
