import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Box, Text } from "@earendil-works/pi-tui";
import { createHash } from "node:crypto";

const ENTRY_TYPE = "uka-cache-observation";
const MAX_RECORDS = 200;

type JsonObject = Record<string, unknown>;

interface CacheTimings {
	prefill_ms: number;
	decode_ms?: number;
	tok_per_sec?: number;
	cache_hit_tokens: number;
	new_prefill_tokens?: number;
	cache_hit_rate?: number;
	cache_miss_reason?: string;
	cache_first_diff_pos?: number | null;
}

interface RequestSignature {
	systemSha256: string;
	toolsSha256: string;
	messageHashes: string[];
}

interface MutationObservation {
	kind: "initial" | "none" | "system_prompt" | "tools" | "messages" | "history_rewritten" | "compaction";
	unintended: boolean;
	firstMessageIndex: number | null;
	details: string[];
}

interface PendingRequest {
	id: number;
	turnIndex?: number;
	createdAt: number;
	signature: RequestSignature;
	mutation: MutationObservation;
	duringCompaction: boolean;
	timings?: CacheTimings;
}

interface CacheCostSummary {
	cacheHitTokens?: number;
	newPrefillTokens?: number;
	cacheHitRate?: number;
	prefillMs?: number;
	cacheMissReason?: string;
	cacheFirstDiffPos?: number | null;
}

interface CompactionObservation {
	reason?: string;
	pre?: CacheCostSummary;
	post?: CacheCostSummary;
	cacheHitRateDelta?: number;
	rePrefillTokens?: number;
	rePrefillMs?: number;
}

interface ObservationRecord {
	version: 1;
	requestId: number;
	turnIndex?: number;
	timestamp: number;
	duringCompaction: boolean;
	signature: RequestSignature;
	mutation: MutationObservation;
	timings?: CacheTimings;
	runtime?: unknown;
	runtimeError?: string;
	compaction?: CompactionObservation;
}

function isObject(value: unknown): value is JsonObject {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function stableStringify(value: unknown): string {
	if (value === undefined) return "null";
	if (value === null || typeof value !== "object") return JSON.stringify(value) ?? "null";
	if (Array.isArray(value)) return `[${value.map(stableStringify).join(",")}]`;
	const object = value as JsonObject;
	const keys = Object.keys(object).sort();
	return `{${keys.map((key) => `${JSON.stringify(key)}:${stableStringify(object[key])}`).join(",")}}`;
}

function sha256(value: unknown): string {
	return createHash("sha256").update(stableStringify(value)).digest("hex");
}

function payloadSignature(payload: unknown): RequestSignature | undefined {
	if (!isObject(payload) || !Array.isArray(payload.messages)) return undefined;
	const messages = payload.messages.filter(isObject);
	const systemMessages = messages.filter((message) => message.role === "system");
	return {
		systemSha256: sha256(systemMessages),
		toolsSha256: sha256(payload.tools ?? null),
		messageHashes: messages.map((message) => sha256(message)),
	};
}

function compareSignatures(
	previous: RequestSignature | undefined,
	current: RequestSignature,
	compactionExpected: boolean,
): MutationObservation {
	if (!previous) {
		return { kind: "initial", unintended: false, firstMessageIndex: null, details: [] };
	}

	const details: string[] = [];
	let firstMessageIndex: number | null = null;
	let structuralKind: MutationObservation["kind"] = "none";
	if (previous.systemSha256 !== current.systemSha256) {
		details.push("system prompt SHA-256 changed");
		structuralKind = "system_prompt";
	}
	if (previous.toolsSha256 !== current.toolsSha256) {
		details.push("tools definitions SHA-256 changed");
		if (structuralKind === "none") structuralKind = "tools";
	}

	const overlap = Math.min(previous.messageHashes.length, current.messageHashes.length);
	for (let index = 0; index < overlap; ++index) {
		if (previous.messageHashes[index] !== current.messageHashes[index]) {
			firstMessageIndex = index;
			details.push(`previously sent message ${index} SHA-256 changed`);
			if (structuralKind === "none") structuralKind = "messages";
			break;
		}
	}
	if (firstMessageIndex === null && previous.messageHashes.length > current.messageHashes.length) {
		firstMessageIndex = current.messageHashes.length;
		details.push(`message history shrank from ${previous.messageHashes.length} to ${current.messageHashes.length}`);
		if (structuralKind === "none") structuralKind = "history_rewritten";
	}

	if (structuralKind !== "none" && compactionExpected) {
		return { kind: "compaction", unintended: false, firstMessageIndex, details };
	}
	return {
		kind: structuralKind,
		unintended: structuralKind !== "none",
		firstMessageIndex,
		details,
	};
}

function numeric(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function normalizeTimings(value: unknown): CacheTimings | undefined {
	if (!isObject(value)) return undefined;
	const prefillMs = numeric(value.prefill_ms);
	const hitTokens = numeric(value.cache_hit_tokens);
	if (prefillMs === undefined || hitTokens === undefined) return undefined;
	return {
		prefill_ms: prefillMs,
		decode_ms: numeric(value.decode_ms),
		tok_per_sec: numeric(value.tok_per_sec),
		cache_hit_tokens: hitTokens,
		new_prefill_tokens: numeric(value.new_prefill_tokens),
		cache_hit_rate: numeric(value.cache_hit_rate),
		cache_miss_reason: typeof value.cache_miss_reason === "string" ? value.cache_miss_reason : undefined,
		cache_first_diff_pos: typeof value.cache_first_diff_pos === "number" || value.cache_first_diff_pos === null
			? value.cache_first_diff_pos as number | null
			: undefined,
	};
}

function findTimings(value: unknown, depth = 0): CacheTimings | undefined {
	const direct = normalizeTimings(value);
	if (direct) return direct;
	if (depth >= 5 || !isObject(value)) return undefined;
	for (const child of Object.values(value)) {
		const found = findTimings(child, depth + 1);
		if (found) return found;
	}
	return undefined;
}

function loopbackRuntimeCacheUrl(baseUrl: string | undefined, explicit: boolean): string | undefined {
	if (!baseUrl) return undefined;
	try {
		const url = new URL(baseUrl);
		const loopback = ["localhost", "127.0.0.1", "::1", "[::1]"].includes(url.hostname);
		if (!explicit && !loopback) return undefined;
		const path = url.pathname.replace(/\/+$/, "");
		if (path.endsWith("/v1")) url.pathname = `${path}/runtime/cache`;
		else if (path.includes("/v1/")) url.pathname = `${path.slice(0, path.indexOf("/v1/") + 3)}/runtime/cache`;
		else url.pathname = "/v1/runtime/cache";
		url.search = "";
		url.hash = "";
		return url.toString();
	} catch {
		return undefined;
	}
}

function runtimeCacheUrl(modelBaseUrl: string | undefined): string | undefined {
	const explicit = process.env.UKA_CACHE_OBSERVER_BASE_URL?.trim();
	if (explicit) return loopbackRuntimeCacheUrl(explicit, true);
	return loopbackRuntimeCacheUrl(modelBaseUrl, false);
}

async function fetchRuntimeCache(endpoint: string | undefined): Promise<{ runtime?: unknown; error?: string }> {
	if (!endpoint) return { error: "no loopback UKA base URL available" };
	const controller = new AbortController();
	const timeout = setTimeout(() => controller.abort(), 750);
	try {
		const response = await fetch(endpoint, { signal: controller.signal });
		if (!response.ok) return { error: `GET /v1/runtime/cache returned HTTP ${response.status}` };
		return { runtime: await response.json() };
	} catch (error) {
		return { error: error instanceof Error ? error.message : String(error) };
	} finally {
		clearTimeout(timeout);
	}
}

function costSummary(timings: CacheTimings | undefined): CacheCostSummary | undefined {
	if (!timings) return undefined;
	return {
		cacheHitTokens: timings.cache_hit_tokens,
		newPrefillTokens: timings.new_prefill_tokens,
		cacheHitRate: timings.cache_hit_rate,
		prefillMs: timings.prefill_ms,
		cacheMissReason: timings.cache_miss_reason,
		cacheFirstDiffPos: timings.cache_first_diff_pos,
	};
}

function runtimeCacheSummary(value: unknown): string | undefined {
	if (!isObject(value)) return undefined;
	const live = isObject(value.live) ? numeric(value.live.tokens) : undefined;
	const ram = isObject(value.ram_checkpoint_store) ? value.ram_checkpoint_store : undefined;
	const disk = isObject(value.nvme_checkpoint_disk) ? value.nvme_checkpoint_disk : undefined;
	const ramSlots = ram ? numeric(ram.slots) : undefined;
	const ramBytes = ram ? numeric(ram.bytes) : undefined;
	const diskEntries = disk ? numeric(disk.entries) : undefined;
	const diskBytes = disk ? numeric(disk.bytes) : undefined;
	return `live=${live ?? "?"} tok, ram=${ramSlots ?? "?"} slots/${ramBytes ?? "?"} B, nvme=${diskEntries ?? "?"} entries/${diskBytes ?? "?"} B`;
}

function formatPercent(value: number | undefined): string {
	return value === undefined ? "?" : `${(value * 100).toFixed(1)}%`;
}

export default function (pi: ExtensionAPI) {
	let currentTurnIndex: number | undefined;
	let nextRequestId = 1;
	let pending: PendingRequest[] = [];
	let records: ObservationRecord[] = [];
	let previousSignature: RequestSignature | undefined;
	let compactionActive = false;
	let awaitingPostCompaction = false;
	let compactionReason: string | undefined;
	let preCompactionCost: CacheCostSummary | undefined;

	function latestCost(): CacheCostSummary | undefined {
		for (let index = records.length - 1; index >= 0; --index) {
			const cost = costSummary(records[index].timings);
			if (cost) return cost;
		}
		return undefined;
	}

	function restoreSession(entries: readonly unknown[]): void {
		records = [];
		for (const entry of entries) {
			if (!isObject(entry) || entry.type !== "custom" || entry.customType !== ENTRY_TYPE) continue;
			if (isObject(entry.data) && entry.data.version === 1) {
				records.push(entry.data as unknown as ObservationRecord);
			}
		}
		records = records.slice(-MAX_RECORDS);
		previousSignature = records.at(-1)?.signature;
		nextRequestId = Math.max(0, ...records.map((record) => record.requestId)) + 1;
	}

	async function finalizeRequest(request: PendingRequest, ctx: ExtensionContext): Promise<void> {
		const endpoint = runtimeCacheUrl(ctx.model?.baseUrl);
		const runtimeResult = await fetchRuntimeCache(endpoint);
		if (!request.timings && runtimeResult.error) return;

		const record: ObservationRecord = {
			version: 1,
			requestId: request.id,
			turnIndex: request.turnIndex,
			timestamp: Date.now(),
			duringCompaction: request.duringCompaction,
			signature: request.signature,
			mutation: request.mutation,
			timings: request.timings,
			runtime: runtimeResult.runtime,
			runtimeError: runtimeResult.error,
		};

		if (awaitingPostCompaction && !request.duringCompaction) {
			const post = costSummary(request.timings);
			const delta = preCompactionCost?.cacheHitRate !== undefined && post?.cacheHitRate !== undefined
				? post.cacheHitRate - preCompactionCost.cacheHitRate
				: undefined;
			record.compaction = {
				reason: compactionReason,
				pre: preCompactionCost,
				post,
				cacheHitRateDelta: delta,
				rePrefillTokens: post?.newPrefillTokens,
				rePrefillMs: post?.prefillMs,
			};
			awaitingPostCompaction = false;
		}

		records.push(record);
		if (records.length > MAX_RECORDS) records = records.slice(-MAX_RECORDS);
		pi.appendEntry(ENTRY_TYPE, record);

		const hitRate = request.timings?.cache_hit_rate;
		const newPrefill = request.timings?.new_prefill_tokens;
		const mutation = request.mutation.unintended ? ` mutation:${request.mutation.kind}` : "";
		ctx.ui.setStatus(
			"uka-cache",
			`uka cache ${formatPercent(hitRate)} hit, ${newPrefill ?? "?"} new prefill${mutation}`,
		);
		if (request.mutation.unintended) {
			ctx.ui.notify(
				`UKA cache observer: unintended ${request.mutation.kind} mutation (${request.mutation.details.join("; ")})`,
				"warning",
			);
		}
	}

	pi.registerEntryRenderer<ObservationRecord>(ENTRY_TYPE, (entry, { expanded }, theme) => {
		const data = entry.data;
		const timings = data?.timings;
		const hitRate = formatPercent(timings?.cache_hit_rate);
		const hit = timings?.cache_hit_tokens ?? "?";
		const fresh = timings?.new_prefill_tokens ?? "?";
		const reason = timings?.cache_miss_reason ?? "unavailable";
		const mutation = data?.mutation.kind ?? "unknown";
		const box = new Box(1, 1, (text) => theme.bg("customMessageBg", text));
		box.addChild(new Text(`${theme.fg("accent", "[uka-cache]")} hit ${hit} tok (${hitRate}), new prefill ${fresh} tok, miss=${reason}, mutation=${mutation}`, 0, 0));
		if (expanded && data) {
			const firstDiff = timings?.cache_first_diff_pos === null || timings?.cache_first_diff_pos === undefined
				? "null"
				: String(timings.cache_first_diff_pos);
			box.addChild(new Text(theme.fg("dim", `first_diff=${firstDiff} system=${data.signature.systemSha256.slice(0, 16)} tools=${data.signature.toolsSha256.slice(0, 16)} messages=${data.signature.messageHashes.length}`), 0, 0));
			if (data.mutation.details.length > 0) {
				box.addChild(new Text(theme.fg("warning", data.mutation.details.join("; ")), 0, 0));
			}
			if (data.compaction) {
				const delta = data.compaction.cacheHitRateDelta;
				box.addChild(new Text(theme.fg("dim", `compaction=${data.compaction.reason ?? "?"} re-prefill=${data.compaction.rePrefillTokens ?? "?"} tok / ${data.compaction.rePrefillMs?.toFixed(1) ?? "?"} ms hit-rate-delta=${delta === undefined ? "?" : delta.toFixed(3)}`), 0, 0));
			}
			const runtimeSummary = runtimeCacheSummary(data.runtime);
			if (runtimeSummary) box.addChild(new Text(theme.fg("dim", `runtime ${runtimeSummary}`), 0, 0));
			if (data.runtimeError) box.addChild(new Text(theme.fg("warning", `runtime cache: ${data.runtimeError}`), 0, 0));
		}
		return box;
	});

	pi.registerCommand("uka-cache", {
		description: "Show the latest observed UKA prefix-cache telemetry",
		handler: async (args, ctx) => {
			if (args.trim() === "clear") {
				records = [];
				ctx.ui.setStatus("uka-cache", undefined);
				ctx.ui.notify("UKA cache observer status cleared (persistent entries are append-only)", "info");
				return;
			}
			const latest = records.at(-1);
			if (!latest?.timings) {
				ctx.ui.notify("No UKA cache observation recorded yet", "info");
				return;
			}
			const timings = latest.timings;
			ctx.ui.notify(
				`UKA cache: ${formatPercent(timings.cache_hit_rate)} hit, ${timings.cache_hit_tokens} hit tokens, ${timings.new_prefill_tokens ?? "?"} new prefill tokens, miss=${timings.cache_miss_reason ?? "?"}, mutation=${latest.mutation.kind}`,
				latest.mutation.unintended ? "warning" : "info",
			);
		},
	});

	pi.on("session_start", async (_event, ctx) => {
		restoreSession(ctx.sessionManager.getEntries());
		pending = [];
		compactionActive = false;
		awaitingPostCompaction = false;
		ctx.ui.setStatus("uka-cache", records.length > 0 ? "uka cache observations restored" : undefined);
	});

	pi.on("turn_start", async (event) => {
		currentTurnIndex = event.turnIndex;
	});

	pi.on("session_before_compact", async (event) => {
		compactionActive = true;
		compactionReason = event.reason;
		preCompactionCost = latestCost();
	});

	pi.on("session_compact", async (event) => {
		compactionActive = false;
		awaitingPostCompaction = true;
		compactionReason = event.reason;
	});

	pi.on("session_compact_failed", async () => {
		compactionActive = false;
		awaitingPostCompaction = false;
		preCompactionCost = undefined;
	});

	pi.on("before_provider_request", (event, ctx) => {
		const signature = payloadSignature(event.payload);
		if (!signature || !runtimeCacheUrl(ctx.model?.baseUrl)) return;
		const mutation = compareSignatures(previousSignature, signature, compactionActive || awaitingPostCompaction);
		if (!compactionActive) previousSignature = signature;
		pending.push({
			id: nextRequestId++,
			turnIndex: currentTurnIndex,
			createdAt: Date.now(),
			signature,
			mutation,
			duringCompaction: compactionActive,
		});
		if (pending.length > 12) pending = pending.slice(-12);
	});

	pi.on("provider_stream_event", (event) => {
		const timings = findTimings(event.data);
		if (!timings) return;
		const request = pending.find((item) => !item.timings);
		if (request) request.timings = timings;
	});

	pi.on("message_end", async (event, ctx) => {
		if (event.message.role !== "assistant" || pending.length === 0) return;
		const request = pending.shift();
		if (!request) return;
		await finalizeRequest(request, ctx);
	});
}
