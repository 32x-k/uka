import { createServer } from "node:http";
import { register } from "node:module";

register("./stub-loader.mjs", import.meta.url);

const { default: observer } = await import("../index.ts");

const system = (content) => ({ role: "system", content });
const user = (content) => ({ role: "user", content });
const assistant = (content) => ({ role: "assistant", content });
const toolOutput = (content) => ({ role: "tool", tool_call_id: "call-1", content });

const readTool = {
	type: "function",
	function: {
		name: "read",
		description: "Read a file",
		parameters: { type: "object", properties: { path: { type: "string" } } },
	},
};
const writeTool = {
	type: "function",
	function: {
		name: "write",
		description: "Write a file",
		parameters: { type: "object", properties: { path: { type: "string" } } },
	},
};
const readToolKeysReordered = {
	function: {
		parameters: { properties: { path: { type: "string" } }, type: "object" },
		description: "Read a file",
		name: "read",
	},
	type: "function",
};
const bashTool = {
	type: "function",
	function: {
		name: "bash",
		description: "Run shell",
		parameters: { type: "object", properties: { command: { type: "string" } } },
	},
};

function assert(condition, message) {
	if (!condition) throw new Error(message);
}

async function withHttpServer(handler, run) {
	const server = createServer(handler);
	await new Promise((resolve, reject) => {
		server.once("error", reject);
		server.listen(0, "127.0.0.1", resolve);
	});
	try {
		await run(server.address().port);
	} finally {
		server.closeAllConnections();
		await new Promise((resolve) => server.close(resolve));
	}
}

function jsonResponse(res, status, value) {
	res.writeHead(status, { "content-type": "application/json" });
	res.end(JSON.stringify(value));
}

function createHarness() {
	const handlers = new Map();
	const commands = new Map();
	const appended = [];
	const notifications = [];
	const statuses = [];
	const sessionEntries = [];
	const pi = {
		on(event, handler) {
			handlers.set(event, handler);
			return () => {};
		},
		registerCommand(name, spec) {
			commands.set(name, spec);
		},
		registerEntryRenderer() {},
		appendEntry(customType, data) {
			appended.push({ customType, data });
		},
	};
	const ctx = {
		model: { baseUrl: "http://127.0.0.1:1/v1" },
		sessionManager: { getEntries: () => sessionEntries },
		ui: {
			notify(message, level) {
				notifications.push({ message, level });
			},
			setStatus(key, value) {
				statuses.push({ key, value });
			},
		},
	};
	observer(pi);

	async function emit(event, payload = {}) {
		const handler = handlers.get(event);
		assert(handler, `missing handler for ${event}`);
		return await handler({ type: event, ...payload }, ctx);
	}

	async function send(messages, tools, turnIndex, cacheHitTokens = 10) {
		await emit("turn_start", { turnIndex, timestamp: Date.now() });
		await emit("before_provider_request", { payload: { model: "uka-test", messages, tools } });
		const preSendNotificationCount = notifications.length;
		await emit("provider_stream_event", {
			data: {
				timings: {
					prefill_ms: 4,
					cache_hit_tokens: cacheHitTokens,
					new_prefill_tokens: 20,
					cache_hit_rate: cacheHitTokens / (cacheHitTokens + 20),
					cache_miss_reason: cacheHitTokens > 0 ? "prefix_mismatch" : "cold",
					cache_first_diff_pos: cacheHitTokens,
				},
			},
		});
		await emit("message_end", { message: assistant("done") });
		await new Promise((resolve) => setTimeout(resolve, 0));
		return preSendNotificationCount;
	}

	return { appended, commands, ctx, emit, notifications, send, sessionEntries, statuses };
}

async function runCase(name, initial, next, options = {}) {
	const harness = createHarness();
	const baseTools = initial.tools ?? [readTool];
	await harness.emit("session_start");
	await harness.emit("before_agent_start", { messageType: "user", prompt: "initial", systemPrompt: "", systemPromptOptions: {} });
	await harness.send(initial.messages, baseTools, 0, 0);
	harness.sessionEntries.push(...(options.sessionEntries ?? []));
	if (options.beforeAgentStart) {
		await harness.emit("before_agent_start", { messageType: "user", prompt: "next", systemPrompt: "", systemPromptOptions: {} });
	}
	if (options.treeNavigation) {
		await harness.emit("session_tree", { newLeafId: "new", oldLeafId: "old" });
	}
	if (options.compaction) {
		await harness.emit("session_before_compact", { reason: "manual" });
		await harness.emit("session_compact", { reason: "manual" });
	}
	if (options.expectInvalidation) {
		await harness.commands.get("uka-cache").handler("expect-invalidation smoke-test", harness.ctx);
	}
	const preSendNotificationCount = await harness.send(next.messages, next.tools ?? baseTools, 1, options.cacheHitTokens ?? 10);
	const record = harness.appended.at(-1)?.data;
	assert(record, `${name}: missing second observation`);
	return { harness, preSendNotificationCount, record };
}

function expectProtection(name, result, classification, issues = []) {
	assert(result.record.protection.classification === classification, `${name}: expected ${classification}, got ${result.record.protection.classification}`);
	for (const issue of issues) {
		assert(result.record.protection.issues.includes(issue), `${name}: missing issue ${issue}`);
	}
}

const base = [system("stable instructions"), user("one")];
const results = [];

{
	const result = await runCase(
		"append-only growth",
		{ messages: base },
		{ messages: [...base, assistant("one done"), user("two")] },
		{ beforeAgentStart: true, cacheHitTokens: 42 },
	);
	expectProtection("append-only growth", result, "append_only");
	const prefix = result.record.clientPrefix;
	const alignment = result.record.alignment;
	assert(prefix.commonMessages === 1, "append-only growth: exact unchanged message count missing");
	assert(prefix.commonChars > 0 && prefix.estimatedTokens > 0, "append-only growth: character/token prefix estimate missing");
	assert(alignment.serverCacheHitTokens === 42, "append-only growth: server cache_hit_tokens not recorded separately");
	assert(alignment.gapTokens === alignment.clientEstimatedPrefixTokens - 42, "append-only growth: API/server gap mismatch");
	assert(typeof alignment.diagnosis === "string" && alignment.diagnosis.length > 0, "append-only growth: alignment diagnosis missing");
	results.push("append-only growth + API/server alignment");
}

{
	const result = await runCase(
		"tail system update",
		{ messages: base },
		{ messages: [...base, system("Updated system prompt section \"runtime\":\n\ntail state"), user("two")] },
	);
	expectProtection("tail system update", result, "append_only");
	assert(!result.record.protection.issues.includes("system_prompt_changed"), "tail system update must not count as leading system mutation");
	results.push("tail system update remains append-only");
}

{
	const result = await runCase(
		"intentional system change",
		{ messages: base },
		{ messages: [system("a substantially different intentional instruction set"), user("one"), user("two")] },
		{ beforeAgentStart: true },
	);
	expectProtection("intentional system change", result, "intentional_invalidation", ["system_prompt_changed"]);
	assert(result.record.protection.intentional, "intentional system change: intentional flag missing");
	results.push("semantic system change at user boundary is intentional");
}

{
	const result = await runCase(
		"mid-run system change",
		{ messages: base },
		{ messages: [system("a substantially different unintended instruction set"), user("one"), user("two")] },
	);
	expectProtection("mid-run system change", result, "unintended_invalidation", ["system_prompt_changed"]);
	assert(result.harness.notifications.some((item) => item.level === "warning" && item.message.includes("before send")), "mid-run system change: pre-send warning missing");
	results.push("mid-run system change warns before send");
}

{
	const result = await runCase(
		"volatile cwd system churn",
		{ messages: [system("stable\n<cwd>\n/work/a\n</cwd>"), user("one")] },
		{ messages: [system("stable\n<cwd>\n/work/b\n</cwd>"), user("one"), user("two")] },
		{ beforeAgentStart: true },
	);
	expectProtection("volatile cwd system churn", result, "unintended_invalidation", ["dynamic_system_prompt"]);
	assert(result.record.protection.warnings.some((warning) => warning.includes("volatile state")), "volatile cwd system churn: tail-placement warning missing");
	results.push("volatile environment churn is guarded");
}

{
	const result = await runCase(
		"semantic tool change",
		{ messages: base, tools: [readTool] },
		{ messages: [...base, user("two")], tools: [readTool, bashTool] },
		{ beforeAgentStart: true },
	);
	expectProtection("semantic tool change", result, "intentional_invalidation", ["tools_changed"]);
	results.push("semantic tool change at user boundary is intentional");
}

{
	const result = await runCase(
		"tool order churn",
		{ messages: base, tools: [readTool, writeTool] },
		{ messages: [...base, user("two")], tools: [writeTool, readTool] },
	);
	expectProtection("tool order churn", result, "unintended_invalidation", ["tools_order_changed"]);
	results.push("tool order churn is unstable");
}

{
	const result = await runCase(
		"tool key serialization churn",
		{ messages: base, tools: [readTool, writeTool] },
		{ messages: [...base, user("two")], tools: [readToolKeysReordered, writeTool] },
	);
	expectProtection("tool key serialization churn", result, "unintended_invalidation", ["tools_serialization_changed"]);
	results.push("tool JSON serialization churn is unstable");
}

{
	const initialMessages = [...base, assistant("answer"), user("last")];
	const nextMessages = [base[0], base[1], user("inserted"), assistant("answer"), user("last"), user("new")];
	const result = await runCase(
		"non-tail insertion",
		{ messages: initialMessages },
		{ messages: nextMessages },
	);
	expectProtection("non-tail insertion", result, "unintended_invalidation", ["non_tail_insertion"]);
	assert(!result.record.protection.tailPlacementOk, "non-tail insertion: tail placement should be false");
	results.push("non-tail insertion is flagged");
}

{
	const result = await runCase(
		"tool output rewrite",
		{ messages: [...base, toolOutput("original")] },
		{ messages: [...base, toolOutput("rewritten"), user("next")] },
	);
	expectProtection("tool output rewrite", result, "unintended_invalidation", ["message_rewritten", "tool_output_rewritten"]);
	results.push("tool output rewrite is flagged");
}

{
	const rewritten = [base[0], user("one intentionally corrected"), user("two")];
	const result = await runCase(
		"context-edit rewrite",
		{ messages: base },
		{ messages: rewritten },
		{ sessionEntries: [{ type: "context_edit", id: "ce-1", targetId: "m-1", replacement: { content: "one intentionally corrected" } }] },
	);
	expectProtection("context-edit rewrite", result, "intentional_invalidation", ["message_rewritten"]);
	assert(result.record.protection.intentionalSignals.some((signal) => signal.startsWith("context_edit")), "context-edit rewrite: intent signal missing");
	assert(result.record.protection.warnings.length > 0, "context-edit rewrite: cache-preservation warning missing");
	results.push("explicit context edit is intentional but still warned");
}

{
	const result = await runCase(
		"tree navigation shrink",
		{ messages: [...base, assistant("answer"), user("branch")] },
		{ messages: base },
		{ treeNavigation: true, beforeAgentStart: true },
	);
	expectProtection("tree navigation shrink", result, "intentional_invalidation", ["history_shrunk"]);
	results.push("tree navigation shrink is intentional");
}

{
	const result = await runCase(
		"compaction shrink",
		{ messages: [...base, assistant("answer"), user("compact me")] },
		{ messages: [system("stable instructions"), user("summary")] },
		{ compaction: true, cacheHitTokens: 0 },
	);
	expectProtection("compaction shrink", result, "compaction");
	assert(result.record.compaction, "compaction shrink: compaction cost record missing");
	results.push("compaction is expected and costed");
}

{
	const result = await runCase(
		"compaction fixed-prefix reuse",
		{ messages: [...base, assistant("answer"), user("compact me")] },
		{ messages: [system("stable instructions"), user("summary")] },
		{ compaction: true, cacheHitTokens: 18 },
	);
	expectProtection("compaction fixed-prefix reuse", result, "compaction");
	assert(result.record.compaction?.post?.cacheHitTokens === 18,
		"compaction fixed-prefix reuse: positive post-compaction system-prefix hit missing");
	assert(result.record.alignment.serverCacheHitTokens === 18,
		"compaction fixed-prefix reuse: server hit not aligned in observation");
	results.push("compaction system-prefix and post-decode hits remain observable");
}

{
	const result = await runCase(
		"manual dynamic invalidation",
		{ messages: [system("stable\ntimestamp 2026-01-01T00:00:00Z"), user("one")] },
		{ messages: [system("stable\ntimestamp 2026-01-01T00:01:00Z"), user("one"), user("two")] },
		{ expectInvalidation: true },
	);
	expectProtection("manual dynamic invalidation", result, "intentional_invalidation", ["dynamic_system_prompt"]);
	assert(result.record.protection.warnings.length > 0, "manual dynamic invalidation: warning should remain visible");
	results.push("manual expectation preserves intentional classification and warning");
}

{
	const updateEntry = {
		type: "message",
		id: "sys-update-1",
		message: { role: "system", content: "Runtime section update", toolsAdded: [bashTool] },
	};
	const result = await runCase(
		"entry-backed mid-run system and tool update",
		{ messages: base, tools: [readTool] },
		{ messages: [system("stable instructions\n\nRuntime section update"), user("one"), user("two")], tools: [readTool, bashTool] },
		{ sessionEntries: [updateEntry] },
	);
	expectProtection("entry-backed mid-run system and tool update", result, "intentional_invalidation", ["system_prompt_changed", "tools_changed"]);
	assert(result.record.protection.intentionalSignals.includes("system_update_entry:1"), "entry-backed update: system intent signal missing");
	assert(result.record.protection.intentionalSignals.includes("tool_update_entry:1"), "entry-backed update: tool intent signal missing");
	results.push("Pi system/tool update entries are explicit intent signals");
}

{
	const firstHarness = createHarness();
	await firstHarness.emit("session_start");
	await firstHarness.send(base, [readTool], 0, 0);
	const firstRecord = firstHarness.appended.at(-1)?.data;
	assert(firstRecord, "restore: missing initial record");
	const restoredHarness = createHarness();
	restoredHarness.sessionEntries.push({ type: "custom", customType: "uka-cache-observation", data: firstRecord });
	await restoredHarness.emit("session_start");
	await restoredHarness.send([...base, assistant("one done"), user("two")], [readTool], 1, 30);
	const restored = restoredHarness.appended.at(-1)?.data;
	assert(restored, "restore: missing post-restore record");
	assert(restored.protection.classification === "append_only", `restore: expected append_only, got ${restored.protection.classification}`);
	assert(restored.clientPrefix.basis === "approximate_hashes", `restore: expected approximate hash basis, got ${restored.clientPrefix.basis}`);
	assert(restored.clientPrefix.commonMessages === 1, "restore: common message prefix missing");
	results.push("restored observations remain comparable without raw prompt persistence");
}

{
	const deleteRequests = [];
	await withHttpServer((req, res) => {
		const url = new URL(req.url, "http://127.0.0.1");
		if (req.method === "GET" && url.pathname === "/v1/models") {
			jsonResponse(res, 200, { object: "list", data: [{ id: "uka-test", object: "model", owned_by: "uka" }] });
			return;
		}
		if (req.method === "DELETE" && url.pathname === "/v1/runtime/cache") {
			deleteRequests.push({ method: req.method, path: url.pathname });
			jsonResponse(res, 200, { status: "cleared" });
			return;
		}
		jsonResponse(res, 404, { error: "not found" });
	}, async (port) => {
		const harness = createHarness();
		harness.ctx.model.baseUrl = `http://127.0.0.1:${port}/v1`;
		await harness.emit("session_shutdown");
	});
	assert(deleteRequests.length === 1, "session_shutdown: uka provider did not receive DELETE /v1/runtime/cache");
	results.push("session_shutdown deletes the runtime cache for a uka provider");
}

{
	const deleteRequests = [];
	await withHttpServer((req, res) => {
		const url = new URL(req.url, "http://127.0.0.1");
		if (req.method === "GET" && url.pathname === "/v1/models") {
			jsonResponse(res, 200, { object: "list", data: [{ id: "other", object: "model", owned_by: "other" }] });
			return;
		}
		if (req.method === "DELETE") deleteRequests.push({ method: req.method, path: url.pathname });
		jsonResponse(res, 404, { error: "not found" });
	}, async (port) => {
		const harness = createHarness();
		harness.ctx.model.baseUrl = `http://127.0.0.1:${port}/v1`;
		await harness.emit("session_shutdown");
	});
	assert(deleteRequests.length === 0, "session_shutdown: non-uka provider received DELETE");
	results.push("session_shutdown does not delete caches for non-uka providers");
}

{
	let deleteSeen = false;
	await withHttpServer((req, res) => {
		const url = new URL(req.url, "http://127.0.0.1");
		if (req.method === "GET" && url.pathname === "/v1/models") {
			jsonResponse(res, 200, { object: "list", data: [{ id: "uka-test", object: "model", owned_by: "uka" }] });
			return;
		}
		if (req.method === "DELETE" && url.pathname === "/v1/runtime/cache") {
			deleteSeen = true;
			req.socket.destroy();
			return;
		}
		jsonResponse(res, 404, { error: "not found" });
	}, async (port) => {
		const harness = createHarness();
		harness.ctx.model.baseUrl = `http://127.0.0.1:${port}/v1`;
		await harness.emit("session_shutdown");
	});
	assert(deleteSeen, "session_shutdown: DELETE error fixture did not run");
	results.push("session_shutdown ignores DELETE errors fail-open");
}

console.log(`pi-uka-cache-observer smoke ok (${results.length} scenarios)`);
