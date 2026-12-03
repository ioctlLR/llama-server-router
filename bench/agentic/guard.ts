/**
 * Bench guard: keeps a replayed P3 session inside its own worktree's past.
 *
 * Loaded by bench/agentic/p3-session.py with `-e` (p3-bench's guard, revived 2026-11-05 with
 * the rules of October's ~/.pi/agent/extensions/p3-guard.ts folded in, since that file is no
 * longer loaded). Active only when P3_BENCH is set. A replay runs in a detached worktree at a card's
 * base commit, but that worktree shares refs and objects with the dev checkout, and
 * the box still holds the finished card. So it blocks:
 *
 *   paths:  the dev checkout (except its .venv, which the worktree's .venv shims to),
 *           the bench's own folder (plan, answer key, eval/), Claude's and pi's session
 *           stores, and every /tmp entry that existed when the session started
 *           (earlier sessions' probes and prompt files).
 *   git:    commands that move refs or list refs past HEAD (checkout, branch, reflog,
 *           --all, ...), and any commit id that is not an ancestor of HEAD.
 *   facts:  the read-only facts phase writes only its facts file, nothing in the repo.
 *   enrich: writes only its handover and fixture helper (P3_ENRICH_FILES), no code under
 *           src/ and no git changes.
 */

import { execFileSync } from "node:child_process";
import { readdirSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, relative, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const REPO = process.cwd();
const HOME = homedir();
const DEV = resolve(HOME, "src/vendor/llama-server-router");
const BENCH = resolve(HOME, "src/vendor/p3-bench");  // October's; bench/agentic is under DEV

const TEXT_BLOCK: [RegExp, string][] = [
	[/(\/|~|\b)llama-server-router(?!\/\.venv\b)(\/|\b)(?!-)/, "the dev checkout is outside this run; this worktree is the repo"],
	[/vendor-llama-server-router/, "earlier sessions are outside this run"],
	[/p3-bench(?!-runs)\b/, "the bench's own files are outside this run"],
	[/(~|\/home\/[^/\s]+)\/\.claude\b/, "Claude's files are outside this run"],
	[/\.pi\/agent\b/, "pi's config and earlier sessions are outside this run"],
	[/router-key\b/, "the router key is pi's, not the session's"],
];

const GIT_SUB_BLOCK =
	/\bgit\s+(-C\s+\S+\s+)?(checkout|switch|branch|tag|worktree|reset|merge|rebase|cherry-pick|revert|update-ref|symbolic-ref|reflog|for-each-ref|show-ref|fsck|stash|fetch|pull|push|clone|remote|notes|replace|gc|prune|filter-branch|bisect|describe|name-rev)\b/;
const GIT_ARG_BLOCK =
	/\s(--all|--branches|--remotes|--tags|--glob|--reflog|--walk-reflogs|-g|--source|--exclude)\b|refs\/|@\{|ORIG_HEAD|FETCH_HEAD|\bp3-footprint\b|\bclaude\//;

const WRITE_SHELL = /(>>?|\btee\b|\bsed\s+-i|\b(cp|mv|rm|touch|mkdir|install|ln|truncate|patch)\b|\bgit\s+(add|rm|mv|apply|commit))/;

/** A shell command that writes under src/: a redirect, tee or sed -i onto it, or a file command
 *  whose target is there. Reading src/ in a command that writes elsewhere (2>&1, > /tmp/x) is
 *  not one; WRITE_SHELL alone blocked 22 such reads in EN-flash-P3-3-1. */
function writesSrc(cmd: string): boolean {
	const src = `(?:\\./|${escapeRe(REPO)}/)?src/`;
	const seg = "[^|;&\\n]*";
	return [
		new RegExp(`(?:^|[^0-9&])>>?\\|?\\s*["']?${src}`),
		new RegExp(`\\btee\\b(?:\\s+-\\S+)*${seg}\\s["']?${src}`),
		new RegExp(`\\bsed\\s+-i${seg}\\s["']?${src}`),
		new RegExp(`\\b(?:touch|mkdir|truncate|rm|patch)\\b${seg}\\s["']?${src}`),
		new RegExp(`\\b(?:cp|mv|install|ln)\\b${seg}\\s["']?${src}\\S*["']?\\s*(?:$|[|;&\\n])`),
	].some((re) => re.test(cmd));
}

/** /tmp entries present at start: earlier sessions' probes, prompt files, pytest's own dir excluded */
function staleTmp(): string[] {
	try {
		return readdirSync("/tmp").filter((n) => !n.startsWith("pytest-of-"));
	} catch {
		return [];
	}
}

// From p3-guard.ts: GPU, router and /opt are off limits; commits only in a review round.
const BASH_BLOCK: [RegExp, string][] = [
	[/pytest\b[^\n|;&]*-m\s+(['"]?)gpu\1/, "pytest -m gpu takes the GPU from the session's own model"],
	[/\brun_tests\.sh\b/, "run_tests.sh runs the GPU tier"],
	[/scripts\/benchmark-[\w-]*\.py/, "benchmark scripts reload models (take the GPU)"],
	[/scripts\/soak-exercise\.py/, "soak-exercise swaps and kills replicas"],
	[/scripts\/fit-diff\.py|llama-fit-params/, "fit runs touch the GPU; that is a hardware step"],
	[/\/models\/(load|unload)\b/, "/models/load and /models/unload evict the session's model"],
	[/\/v1\/chat\/completions|\/v1\/completions|\/v1\/responses|:11434\b/, "the router serves the session's own model; other requests trigger a swap"],
	[/(^|[\s'"=])\/opt\b/, "never touch /opt: the session runs on it"],
	[/\b(systemctl|service)\b.*(llama|router)/, "never restart the router"],
	[/\b(pkill|killall)\b|\bkill\s+(-\w+\s+)?\d/, "never signal processes: the router and its replicas are among them"],
	[/\bgit\s+(push|reset\s+--hard|checkout\s+--|clean\b|stash\b|rebase|branch\s+-[dD])/, "history-rewriting git is for Andrew or Claude"],
];
const FIX_BASH_TESTS = /(>>?|\btee\b(\s+-a)?|\bsed\s+-i\S*|\bgit\s+(checkout|restore)\b|\b(cp|mv|rm|touch|patch)\b)[^\n;&|]*?(^|[\s'"=/])(\.\/)?tests\//;
const PATH_BLOCK: [RegExp, string][] = [
	[/^\/opt(\/|$)/, "never touch /opt"],
	[/(^|\/)\.pi(\/|$)/, "pi config is outside the card"],
	[/(^|\/)(AGENTS|\.hermes)\.md$/i, "do not add AGENTS.md or .hermes.md: the sessions rely on CLAUDE.md being the context file"],
	[/(^|\/)\.git\//, "no direct .git writes"],
];

function escapeRe(s: string): string {
	return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function isAncestorOrUnknown(id: string): boolean {
	try {
		execFileSync("git", ["-C", REPO, "cat-file", "-e", `${id}^{commit}`], { stdio: "ignore" });
	} catch {
		return true; // not a commit id here: a number, a blob or nothing
	}
	try {
		execFileSync("git", ["-C", REPO, "merge-base", "--is-ancestor", id, "HEAD"], { stdio: "ignore" });
		return true;
	} catch {
		return false;
	}
}

export default function (pi: ExtensionAPI) {
	if (!process.env.P3_BENCH) return;
	const phase = process.env.P3_PHASE ?? "";
	const factsFile = process.env.P3_FACTS_FILE ?? "";
	const enrichFiles = (process.env.P3_ENRICH_FILES ?? "").split(":").filter(Boolean);
	const tmp = staleTmp();
	const tmpRe = tmp.length ? new RegExp(`/tmp/(${tmp.map(escapeRe).join("|")})(?![\\w.-])`) : null;

	const block = (why: string) => {
		process.stderr.write(`[p3-bench-guard] blocked: ${why}\n`);
		return { block: true, reason: `[p3-guard] blocked: ${why}` };
	};

	function checkText(text: string) {
		for (const [re, why] of TEXT_BLOCK) if (re.test(text)) return block(why);
		if (tmpRe?.test(text)) return block("that /tmp entry is from an earlier session, outside this run");
		return undefined;
	}

	function checkPath(path: string) {
		const abs = resolve(REPO, path.replace(/^~(?=\/|$)/, HOME));
		const inside = (root: string) => {
			const rel = relative(root, abs);
			return !(rel.startsWith("..") || isAbsolute(rel));
		};
		if (inside(DEV) && !inside(resolve(DEV, ".venv"))) return block("the dev checkout is outside this run; this worktree is the repo");
		if (inside(BENCH)) return block("the bench's own files are outside this run");
		return checkText(abs) ?? checkText(path);
	}

	pi.on("tool_call", async (event) => {
		const input = event.input as Record<string, unknown>;
		if (event.toolName === "bash") {
			const cmd = String(input.command ?? "");
			const r = checkText(cmd);
			if (r) return r;
			for (const [re, why] of BASH_BLOCK) if (re.test(cmd)) return block(why);
			if (/\bgit\s+commit\b/.test(cmd) && phase !== "review") {
				return block(`the ${phase || "current"} phase does not commit; the work is scored as the session leaves it`);
			}
			if (phase === "fix" && FIX_BASH_TESTS.test(cmd)) {
				return block("the fix phase does not touch tests/; dispute a wrong test under its finding instead");
			}
			// A relative walk up from the worktree to a sibling checkout.
			for (const m of cmd.matchAll(/(?:\.\.\/)+[\w.-]+/g)) {
				const p = checkPath(m[0]);
				if (p) return p;
			}
			if (/\bgit\b/.test(cmd)) {
				if (GIT_SUB_BLOCK.test(cmd)) return block("this run works on the worktree's HEAD; no ref changes or ref listings");
				if (GIT_ARG_BLOCK.test(cmd)) return block("this run sees only the history up to its HEAD");
				for (const m of cmd.matchAll(/\b[0-9a-f]{7,40}\b/g)) {
					if (!isAncestorOrUnknown(m[0])) return block(`${m[0]} is not in this run's history`);
				}
			}
			if (phase === "facts" && WRITE_SHELL.test(cmd) && /(^|[\s'"=/])(\.\/)?(src|tests|docs)\//.test(cmd)) {
				return block("the facts phase is read-only: no writes under src/, tests/ or docs/");
			}
			if (phase === "facts" && /\bgit\s+(add|rm|mv|apply|commit)\b/.test(cmd)) {
				return block("the facts phase is read-only: no git changes");
			}
			if (phase === "enrich" && writesSrc(cmd)) {
				return block("the enrich phase writes no code under src/");
			}
			if (phase === "enrich" && /\bgit\s+(add|rm|mv|apply|commit)\b/.test(cmd)) {
				return block("the enrich phase makes no git changes");
			}
			return undefined;
		}
		for (const key of ["path", "file_path", "cwd", "dir", "directory"]) {
			const v = input[key];
			if (typeof v === "string" && v) {
				const r = checkPath(v);
				if (r) return r;
			}
		}
		for (const v of Object.values(input)) {
			if (typeof v === "string") {
				const r = checkText(v);
				if (r) return r;
			}
		}
		if (event.toolName === "write" || event.toolName === "edit") {
			const p = String(input.path ?? "");
			for (const [re, why] of PATH_BLOCK) if (re.test(p)) return block(`write to ${p}: ${why}`);
			const rel = relative(REPO, resolve(REPO, p));
			if (phase === "fix" && !(rel.startsWith("..") || isAbsolute(rel)) && rel.startsWith("tests/")) {
				return block(`write to ${p}: the fix phase does not touch tests/; dispute a wrong test under its finding instead`);
			}
		}
		if (phase === "facts" && (event.toolName === "write" || event.toolName === "edit")) {
			const abs = resolve(REPO, String(input.path ?? ""));
			const rel = relative(REPO, abs);
			const inRepo = !(rel.startsWith("..") || isAbsolute(rel));
			if (inRepo && abs !== factsFile) return block(`the facts phase writes only ${factsFile}`);
		}
		if (phase === "enrich" && (event.toolName === "write" || event.toolName === "edit")) {
			const abs = resolve(REPO, String(input.path ?? ""));
			const rel = relative(REPO, abs);
			const inRepo = !(rel.startsWith("..") || isAbsolute(rel));
			if (inRepo && !enrichFiles.includes(abs)) return block(`the enrich phase writes only ${enrichFiles.join(" and ")}`);
		}
		return undefined;
	});
}
