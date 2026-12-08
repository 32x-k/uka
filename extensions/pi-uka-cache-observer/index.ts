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
	systemLength: number;
	toolsSha256: string;
	toolsCanonicalSha256: string;
	toolsUnorderedSha256: string;
	toolsExactUnorderedSha256: string;
	toolsLength: number;
	messageHashes: string[];
	messageLengths: number[];
	messageRoles: string[];
	transcriptSha256: string;
	transcriptLength: number;
}

interface PayloadState {
	signature: RequestSignature;
	systemText: string;
	transcriptText: string;
}

type ProtectionClassification =
	| "initial"
	| "stable"
	| "append_only"
	| "intentional_invalidation"
	| "unintended_invalidation"
	| "compaction";

interface PrefixProtection {
	classification: ProtectionClassification;
	intentional: boolean;
	unintended: boolean;
	cacheInvalidation: boolean;
	appendOnly: boolean;
	tailPlacementOk: boolean;
	firstMessageIndex: number | null;
	issues: string[];
	details: string[];
	warnings: string[];
	intentionalSignals: string[];
}

interface MutationObservation {
	kind: "initial" | "none" | "system_prompt" | "tools" | "messages" | "history_rewritten" | "compaction";
	unintended: boolean;
	intentional: boolean;
	firstMessageIndex: number | null;
	details: string[];
}

interface ClientPrefixObservation {
	basis: "initial" | "exact_transcript" | "approximate_hashes";
	comparedWith: "previous_request" | "none";
	commonMessages: number;
	commonChars: number;
	estimatedTokens: number;
	totalChars: number;
	totalMessages: number;
	coverageChars: number;
	systemStable: boolean;
	toolsStable: boolean;
}

interface PrefixAlignment {
	serverCacheHitTokens?: number;
	clientEstimatedPrefixTokens: number;
	gapTokens?: number;
	reuseRatio?: number;
	diagnosis: string;
}

interface PendingRequest {
	id: number;
	turnIndex?: number;
	createdAt: number;
	signature: RequestSignature;
	protection: PrefixProtection;
	mutation: MutationObservation;
	clientPrefix: ClientPrefixObservation;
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
	version: 2;
	requestId: number;
	turnIndex?: number;
	timestamp: number;
	duringCompaction: boolean;
	signature: RequestSignature;
	protection: PrefixProtection;
	mutation: MutationObservation;
	clientPrefix: ClientPrefixObservation;
	alignment?: PrefixAlignment;
	timings?: CacheTimings;
	runtime?: unknown;
	runtimeError?: string;
	compaction?: CompactionObservation;
}

interface MessageSequenceAnalysis {
	kind: "stable" | "append_only" | "non_tail_insertion" | "history_shrunk" | "history_reordered" | "history_rewritten";
	commonPrefix: number;
	firstMismatch: number | null;
	appended: number;
}

interface IntentContext {
	compactionExpected: boolean;
	userRunBoundary: boolean;
	contextEditCount: number;
	systemUpdateEntryCount: number;
	toolUpdateEntryCount: number;
	treeNavigation: boolean;
	manualInvalidation: boolean;
	manualInvalidationNote?: string;
}

interface SessionIntentScan {
	contextEditCount: number;
	systemUpdateEntryCount: number;
	toolUpdateEntryCount: number;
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

function exactJsonStringify(value: unknown): string {
	try {
		return JSON.stringify(value ?? null) ?? "null";
	} catch {
		return stableStringify(value ?? null);
	}
}

function sha256Text(value: string): string {
	return createHash("sha256").update(value).digest("hex");
}

function sha256(value: unknown): string {
	return sha256Text(stableStringify(value));
}

function extractText(value: unknown): string {
	if (typeof value === "string") return value;
	if (Array.isArray(value)) {
		return value.map((part) => {
			if (typeof part === "string") return part;
			if (isObject(part) && typeof part.text === "string") return part.text;
			return stableStringify(part);
		}).join("\n");
	}
	return stableStringify(value ?? null);
}

function payloadState(payload: unknown): PayloadState | undefined {
	if (!isObject(payload) || !Array.isArray(payload.messages)) return undefined;
	const messages = payload.messages.filter(isObject);
	const leadingPromptRole = (message: JsonObject) => message.role === "system" || message.role === "developer";
	let leadingSystemCount = 0;
	while (leadingSystemCount < messages.length && leadingPromptRole(messages[leadingSystemCount])) ++leadingSystemCount;
	const systemMessages = messages.slice(0, leadingSystemCount);
	const conversationMessages = messages.slice(leadingSystemCount);
	const systemCanonical = stableStringify(systemMessages);
	const systemText = systemMessages.map((message) => extractText(message.content)).join("\n");
	const toolsExact = exactJsonStringify(payload.tools ?? null);
	const toolsCanonical = stableStringify(payload.tools ?? null);
	const toolsUnordered = Array.isArray(payload.tools)
		? payload.tools.map((tool) => stableStringify(tool)).sort().join("\n")
		: toolsCanonical;
	const toolsExactUnordered = Array.isArray(payload.tools)
		? payload.tools.map((tool) => exactJsonStringify(tool)).sort().join("\n")
		: toolsExact;
	const messageTexts = conversationMessages.map((message) => stableStringify(message));
	const transcriptText = [
		"system",
		systemCanonical,
		"tools",
		toolsExact,
		"messages",
		messageTexts.join("\n"),
	].join("\n");
	return {
		signature: {
			systemSha256: sha256Text(systemCanonical),
			systemLength: systemCanonical.length,
			toolsSha256: sha256Text(toolsExact),
			toolsCanonicalSha256: sha256Text(toolsCanonical),
			toolsUnorderedSha256: sha256Text(toolsUnordered),
			toolsExactUnorderedSha256: sha256Text(toolsExactUnordered),
			toolsLength: toolsExact.length,
			messageHashes: messageTexts.map((text) => sha256Text(text)),
			messageLengths: messageTexts.map((text) => text.length),
			messageRoles: conversationMessages.map((message) => typeof message.role === "string" ? message.role : "unknown"),
			transcriptSha256: sha256Text(transcriptText),
			transcriptLength: transcriptText.length,
		},
		systemText,
		transcriptText,
	};
}

function commonArrayPrefix(previous: readonly string[], current: readonly string[]): number {
	const overlap = Math.min(previous.length, current.length);
	let index = 0;
	while (index < overlap && previous[index] === current[index]) ++index;
	return index;
}

function commonStringPrefix(previous: string, current: string): number {
	const overlap = Math.min(previous.length, current.length);
	let index = 0;
	while (index < overlap && previous.charCodeAt(index) === current.charCodeAt(index)) ++index;
	return index;
}

function isSubsequence(needle: readonly string[], haystack: readonly string[]): boolean {
	let position = 0;
	for (const value of haystack) {
		if (value === needle[position]) ++position;
		if (position === needle.length) return true;
	}
	return needle.length === 0;
}

function analyzeMessageSequence(previous: RequestSignature, current: RequestSignature): MessageSequenceAnalysis {
	const commonPrefix = commonArrayPrefix(previous.messageHashes, current.messageHashes);
	const previousRest = previous.messageHashes.slice(commonPrefix);
	const currentRest = current.messageHashes.slice(commonPrefix);
	const firstMismatch = commonPrefix < Math.max(previous.messageHashes.length, current.messageHashes.length) ? commonPrefix : null;
	if (previousRest.length === 0) {
		return {
			kind: currentRest.length === 0 ? "stable" : "append_only",
			commonPrefix,
			firstMismatch,
			appended: currentRest.length,
		};
	}
	if (currentRest.length === 0) {
		return { kind: "history_shrunk", commonPrefix, firstMismatch, appended: 0 };
	}
	if (isSubsequence(previousRest, currentRest)) {
		return { kind: "non_tail_insertion", commonPrefix, firstMismatch, appended: currentRest.length - previousRest.length };
	}
	if (isSubsequence(currentRest, previousRest)) {
		return { kind: "history_shrunk", commonPrefix, firstMismatch, appended: 0 };
	}
	const currentSet = new Set(currentRest);
	const retained = previousRest.filter((hash) => currentSet.has(hash)).length;
	if (retained === previousRest.length) {
		return { kind: "history_reordered", commonPrefix, firstMismatch, appended: currentRest.length - previousRest.length };
	}
	return { kind: "history_rewritten", commonPrefix, firstMismatch, appended: Math.max(0, currentRest.length - previousRest.length) };
}

function changedSegments(previous: string, current: string): { removed: string; inserted: string; changedChars: number; start: number } {
	const prefix = commonStringPrefix(previous, current);
	let suffix = 0;
	while (
		suffix < previous.length - prefix &&
		suffix < current.length - prefix &&
		previous.charCodeAt(previous.length - 1 - suffix) === current.charCodeAt(current.length - 1 - suffix)
	) {
		++suffix;
	}
	const removed = previous.slice(prefix, previous.length - suffix);
	const inserted = current.slice(prefix, current.length - suffix);
	return { removed, inserted, changedChars: removed.length + inserted.length, start: prefix };
}

const VOLATILE_VALUE_PATTERN = /\b(?:\d{4}-\d{2}-\d{2}(?:[T ][0-2]?\d:[0-5]\d(?::[0-5]\d)?(?:\.\d+)?(?:Z|[+-][0-2]?\d:?[0-5]\d)?)?|[0-2]?\d:[0-5]\d(?::[0-5]\d)?\s?(?:UTC|GMT|Z)?|1[5-9]\d{8}(?:\d{3})?|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b/i;
const VOLATILE_LABEL_PATTERN = /\b(?:current\s+(?:date|time|datetime)|timestamp|time\s*zone|uptime|load\s*average|memory\s+usage|git\s+branch|working\s+directory|cwd|environment\s+state|env\s+state|volatile\s+state)\b/i;

function looksLikeDynamicSystemChange(previousText: string | undefined, currentText: string): boolean {
	if (previousText === undefined || previousText === currentText) return false;
	const diff = changedSegments(previousText, currentText);
	const changedText = `${diff.removed}\n${diff.inserted}`;
	if (VOLATILE_VALUE_PATTERN.test(changedText) || VOLATILE_LABEL_PATTERN.test(changedText)) return true;
	const smallChange = diff.changedChars <= 240 || diff.changedChars <= Math.max(32, Math.floor(Math.max(previousText.length, currentText.length) * 0.08));
	if (!smallChange) return false;
	const windowStart = Math.max(0, diff.start - 120);
	const windowEnd = Math.min(currentText.length, diff.start + diff.inserted.length + 120);
	const changeWindow = currentText.slice(windowStart, windowEnd);
	return VOLATILE_LABEL_PATTERN.test(changeWindow);
}

function estimateTokens(chars: number): number {
	return Math.ceil(chars / 3.5);
}

function clientPrefixObservation(
	previous: { signature: RequestSignature; transcriptText?: string } | undefined,
	current: PayloadState,
): ClientPrefixObservation {
	const totalMessages = current.signature.messageHashes.length;
	const totalChars = current.signature.transcriptLength;
	if (!previous) {
		return {
			basis: "initial",
			comparedWith: "none",
			commonMessages: 0,
			commonChars: 0,
			estimatedTokens: 0,
			totalChars,
			totalMessages,
			coverageChars: 0,
			systemStable: false,
			toolsStable: false,
		};
	}
	const commonMessages = commonArrayPrefix(previous.signature.messageHashes, current.signature.messageHashes);
	const systemStable = previous.signature.systemSha256 === current.signature.systemSha256;
	const toolsStable = previous.signature.toolsSha256 === current.signature.toolsSha256;
	let commonChars: number;
	let basis: ClientPrefixObservation["basis"];
	if (previous.transcriptText !== undefined) {
		commonChars = commonStringPrefix(previous.transcriptText, current.transcriptText);
		basis = "exact_transcript";
	} else {
		commonChars = current.signature.messageLengths.slice(0, commonMessages).reduce((sum, length) => sum + length + 1, 0);
		if (systemStable) commonChars += current.signature.systemLength + 1;
		if (toolsStable) commonChars += current.signature.toolsLength + 1;
		basis = "approximate_hashes";
	}
	commonChars = Math.min(commonChars, totalChars);
	return {
		basis,
		comparedWith: "previous_request",
		commonMessages,
		commonChars,
		estimatedTokens: estimateTokens(commonChars),
		totalChars,
		totalMessages,
		coverageChars: totalChars > 0 ? commonChars / totalChars : 0,
		systemStable,
		toolsStable,
	};
}

function legacyMutationKind(protection: PrefixProtection): MutationObservation["kind"] {
	if (protection.classification === "initial") return "initial";
	if (protection.classification === "compaction") return "compaction";
	if (protection.issues.includes("system_prompt_changed")) return "system_prompt";
	if (protection.issues.some((issue) => issue.startsWith("tools_"))) return "tools";
	if (protection.issues.some((issue) => issue.includes("history") || issue.includes("message") || issue.includes("tool_output"))) return "history_rewritten";
	return "none";
}

function comparePayloads(
	previous: { signature: RequestSignature; systemText?: string; transcriptText?: string; turnIndex?: number } | undefined,
	current: PayloadState,
	currentTurnIndex: number | undefined,
	intent: IntentContext,
): { protection: PrefixProtection; mutation: MutationObservation; clientPrefix: ClientPrefixObservation } {
	const clientPrefix = clientPrefixObservation(previous, current);
	if (!previous) {
		const protection: PrefixProtection = {
			classification: "initial",
			intentional: false,
			unintended: false,
			cacheInvalidation: false,
			appendOnly: true,
			tailPlacementOk: true,
			firstMessageIndex: null,
			issues: [],
			details: [],
			warnings: [],
			intentionalSignals: [],
		};
		return {
			protection,
			mutation: { kind: "initial", unintended: false, intentional: false, firstMessageIndex: null, details: [] },
			clientPrefix,
		};
	}

	const previousSignature = previous.signature;
	const currentSignature = current.signature;
	const details: string[] = [];
	const warnings: string[] = [];
	const issues: string[] = [];
	const intentionalSignals: string[] = [];
	if (intent.userRunBoundary) intentionalSignals.push("user_run_boundary");
	if (intent.contextEditCount > 0) intentionalSignals.push(`context_edit:${intent.contextEditCount}`);
	if (intent.systemUpdateEntryCount > 0) intentionalSignals.push(`system_update_entry:${intent.systemUpdateEntryCount}`);
	if (intent.toolUpdateEntryCount > 0) intentionalSignals.push(`tool_update_entry:${intent.toolUpdateEntryCount}`);
	if (intent.treeNavigation) intentionalSignals.push("session_tree_navigation");
	if (intent.manualInvalidation) intentionalSignals.push("manual_expectation");
	if (intent.compactionExpected) intentionalSignals.push("compaction");

	const systemChanged = previousSignature.systemSha256 !== currentSignature.systemSha256;
	const dynamicSystem = systemChanged && looksLikeDynamicSystemChange(previous.systemText, current.systemText);
	if (systemChanged) {
		issues.push("system_prompt_changed");
		details.push("system prompt SHA-256 changed");
	}
	if (dynamicSystem) {
		issues.push("dynamic_system_prompt");
		details.push("system prompt delta resembles volatile timestamp or environment state");
		warnings.push("volatile state was detected in the system prompt; prefer tail placement in a new message or tool result");
	}

	const toolsExactChanged = previousSignature.toolsSha256 !== currentSignature.toolsSha256;
	const toolsCanonicalSame = previousSignature.toolsCanonicalSha256 === currentSignature.toolsCanonicalSha256;
	const toolsUnorderedSame = previousSignature.toolsUnorderedSha256 === currentSignature.toolsUnorderedSha256;
	const toolsExactUnorderedSame = previousSignature.toolsExactUnorderedSha256 === currentSignature.toolsExactUnorderedSha256;
	const toolsSerializationChanged = toolsExactChanged && !toolsExactUnorderedSame && toolsUnorderedSame;
	const toolsOrderChanged = toolsExactChanged && !toolsCanonicalSame && toolsUnorderedSame;
	const toolsSemanticChanged = !toolsUnorderedSame;
	if (toolsSerializationChanged) {
		issues.push("tools_serialization_changed");
		details.push("tools JSON key serialization changed while canonical tool definitions remained identical");
		warnings.push("tool JSON serialization is unstable; preserve key order so the serialized prefix remains cacheable");
	}
	if (toolsOrderChanged) {
		issues.push("tools_order_changed");
		details.push("tool definition order changed without a semantic tool-set change");
		warnings.push("tool definition order changed; keep tool order stable unless the tool set is intentionally changed");
	}
	if (toolsSemanticChanged) {
		issues.push("tools_changed");
		details.push("tools definitions SHA-256 changed semantically");
	}

	const sequence = analyzeMessageSequence(previousSignature, currentSignature);
	const historyViolation = sequence.kind !== "stable" && sequence.kind !== "append_only";
	if (sequence.kind === "append_only") {
		details.push(`appended ${sequence.appended} message${sequence.appended === 1 ? "" : "s"} at the tail`);
	} else if (sequence.kind === "non_tail_insertion") {
		issues.push("non_tail_insertion");
		details.push(`new message content was inserted before the tail at conversation message ${sequence.firstMismatch ?? "?"}`);
		warnings.push("conversation history is not append-only; place new dynamic state at the tail instead of inserting it earlier");
	} else if (sequence.kind === "history_shrunk") {
		issues.push("history_shrunk");
		details.push(`message history shrank or deleted content at conversation message ${sequence.firstMismatch ?? "?"}`);
		warnings.push("previously sent conversation content was removed rather than preserved as an append-only prefix");
	} else if (sequence.kind === "history_reordered") {
		issues.push("history_reordered");
		details.push(`previously sent messages were reordered at conversation message ${sequence.firstMismatch ?? "?"}`);
		warnings.push("previously sent messages were reordered; stable order is required for prefix reuse");
	} else if (sequence.kind === "history_rewritten") {
		issues.push("message_rewritten");
		const index = sequence.firstMismatch;
		const role = index === null ? undefined : previousSignature.messageRoles[index] ?? currentSignature.messageRoles[index];
		const toolOutput = role?.toLowerCase().includes("tool") ?? false;
		if (toolOutput) issues.push("tool_output_rewritten");
		details.push(toolOutput
			? `tool output at conversation message ${index} was retroactively rewritten`
			: `previously sent conversation message ${index} was retroactively rewritten`);
		warnings.push(toolOutput
			? "a sent tool output was rewritten; append a correction at the tail to preserve both meaning and cache prefix"
			: "a sent message was rewritten; append a correction at the tail unless the invalidation is intentional");
	}

	const stabilityViolation = dynamicSystem || toolsSerializationChanged || toolsOrderChanged;
	const explicitHistoryIntent = intent.contextEditCount > 0 || intent.treeNavigation || intent.manualInvalidation;
	const explicitSystemIntent = intent.userRunBoundary || intent.systemUpdateEntryCount > 0 || intent.manualInvalidation;
	const explicitToolIntent = intent.userRunBoundary || intent.toolUpdateEntryCount > 0 || intent.manualInvalidation;
	const cacheInvalidation = systemChanged || toolsExactChanged || historyViolation;
	let unintended = stabilityViolation && !intent.manualInvalidation;
	if (systemChanged && !explicitSystemIntent) unintended = true;
	if (toolsSemanticChanged && !explicitToolIntent) unintended = true;
	if (historyViolation && !explicitHistoryIntent) unintended = true;
	if (intent.manualInvalidation && intent.manualInvalidationNote) {
		details.push(`manual invalidation note: ${intent.manualInvalidationNote}`);
	}

	let classification: ProtectionClassification;
	if (intent.compactionExpected && cacheInvalidation) {
		classification = "compaction";
		unintended = false;
	} else if (!cacheInvalidation) {
		classification = sequence.kind === "append_only" ? "append_only" : "stable";
	} else if (unintended) {
		classification = "unintended_invalidation";
	} else {
		classification = "intentional_invalidation";
	}

	const protection: PrefixProtection = {
		classification,
		intentional: cacheInvalidation && !unintended,
		unintended,
		cacheInvalidation,
		appendOnly: !systemChanged && !toolsExactChanged && (sequence.kind === "stable" || sequence.kind === "append_only"),
		tailPlacementOk: !historyViolation,
		firstMessageIndex: historyViolation ? sequence.firstMismatch : null,
		issues,
		details,
		warnings,
		intentionalSignals,
	};
	const mutation: MutationObservation = {
		kind: legacyMutationKind(protection),
		unintended,
		intentional: protection.intentional,
		firstMessageIndex: historyViolation ? sequence.firstMismatch : null,
		details: [...details],
	};
	return { protection, mutation, clientPrefix };
}

function alignClientPrefixWithServer(clientPrefix: ClientPrefixObservation, timings: CacheTimings | undefined): PrefixAlignment {
	const clientEstimated = clientPrefix.estimatedTokens;
	if (!timings) {
		return {
			clientEstimatedPrefixTokens: clientEstimated,
			diagnosis: "server_timings_unavailable",
		};
	}
	const serverHit = timings.cache_hit_tokens;
	const gap = clientEstimated - serverHit;
	const ratio = clientEstimated > 0 ? serverHit / clientEstimated : undefined;
	let diagnosis: string;
	if (clientEstimated === 0) {
		diagnosis = serverHit === 0 ? "aligned_cold_start" : "server_reused_without_client_prefix";
	} else if (ratio !== undefined && ratio >= 0.85 && ratio <= 1.15) {
		diagnosis = "approximately_aligned_estimate";
	} else if (gap > 0) {
		diagnosis = "client_prefix_not_fully_reused";
	} else {
		diagnosis = "server_reused_more_than_client_estimate";
	}
	return {
		serverCacheHitTokens: serverHit,
		clientEstimatedPrefixTokens: clientEstimated,
		gapTokens: gap,
		reuseRatio: ratio,
		diagnosis,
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

function runtimeModelsUrl(cacheEndpoint: string): string | undefined {
	if (!cacheEndpoint.endsWith("/runtime/cache")) return undefined;
	return `${cacheEndpoint.slice(0, -"/runtime/cache".length)}/models`;
}

async function deleteUkaRuntimeCache(cacheEndpoint: string | undefined): Promise<void> {
	if (!cacheEndpoint) return;
	const modelsEndpoint = runtimeModelsUrl(cacheEndpoint);
	if (!modelsEndpoint) return;
	const controller = new AbortController();
	const timeout = setTimeout(() => controller.abort(), 2000);
	try {
		const modelsResponse = await fetch(modelsEndpoint, { signal: controller.signal });
		if (!modelsResponse.ok) return;
		const models: unknown = await modelsResponse.json();
		const isUka = isObject(models) && Array.isArray(models.data) &&
			models.data.some((model) => isObject(model) && model.owned_by === "uka");
		if (!isUka) return;
		const deleteResponse = await fetch(cacheEndpoint, { method: "DELETE", signal: controller.signal });
		await deleteResponse.arrayBuffer();
	} catch {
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
	const ramMaxSlots = ram ? numeric(ram.max_slots) : undefined;
	const ramHits = ram ? numeric(ram.hits) : undefined;
	const ramBytes = ram ? numeric(ram.bytes) : undefined;
	const diskEntries = disk ? numeric(disk.entries) : undefined;
	const diskBytes = disk ? numeric(disk.bytes) : undefined;
	const slots = ramMaxSlots === undefined ? `${ramSlots ?? "?"}` : `${ramSlots ?? "?"}/${ramMaxSlots}`;
	return `live=${live ?? "?"} tok, ram=${slots} slots/${ramBytes ?? "?"} B, hits=${ramHits ?? "?"}, nvme=${diskEntries ?? "?"} entries/${diskBytes ?? "?"} B`;
}

function formatPercent(value: number | undefined): string {
	return value === undefined ? "?" : `${(value * 100).toFixed(1)}%`;
}

function formatSigned(value: number | undefined): string {
	if (value === undefined) return "?";
	return value >= 0 ? `+${value}` : String(value);
}

export default function (pi: ExtensionAPI) {
	let currentTurnIndex: number | undefined;
	let nextRequestId = 1;
	let pending: PendingRequest[] = [];
	let records: ObservationRecord[] = [];
	let previousPayload: PayloadState | undefined;
	let restoredSignature: RequestSignature | undefined;
	let restoredTurnIndex: number | undefined;
	let compactionActive = false;
	let awaitingPostCompaction = false;
	let compactionReason: string | undefined;
	let preCompactionCost: CacheCostSummary | undefined;
	let userRunBoundaryPending = false;
	let treeNavigationPending = false;
	let manualInvalidationPending = false;
	let manualInvalidationNote: string | undefined;
	let seenIntentEntryIds = new Set<string>();

	function latestCost(): CacheCostSummary | undefined {
		for (let index = records.length - 1; index >= 0; --index) {
			const cost = costSummary(records[index].timings);
			if (cost) return cost;
		}
		return undefined;
	}

	function restoreSession(entries: readonly unknown[]): void {
		records = [];
		seenIntentEntryIds = new Set();
		for (const entry of entries) {
			if (!isObject(entry)) continue;
			if (isIntentEntry(entry) && typeof entry.id === "string") seenIntentEntryIds.add(entry.id);
			if (entry.type !== "custom" || entry.customType !== ENTRY_TYPE) continue;
			if (isObject(entry.data) && entry.data.version === 2) {
				records.push(entry.data as unknown as ObservationRecord);
			}
		}
		records = records.slice(-MAX_RECORDS);
		const latest = records.at(-1);
		restoredSignature = latest?.signature;
		restoredTurnIndex = latest?.turnIndex;
		previousPayload = undefined;
		nextRequestId = Math.max(0, ...records.map((record) => record.requestId)) + 1;
	}

	function isIntentEntry(entry: JsonObject): boolean {
		if (entry.type === "context_edit") return true;
		return entry.type === "message" && isObject(entry.message) && (entry.message.role === "system" || entry.message.role === "developer");
	}

	function scanSessionIntentEntries(ctx: ExtensionContext): SessionIntentScan {
		const scan: SessionIntentScan = { contextEditCount: 0, systemUpdateEntryCount: 0, toolUpdateEntryCount: 0 };
		for (const entry of ctx.sessionManager.getEntries()) {
			if (!isObject(entry) || !isIntentEntry(entry)) continue;
			const id = typeof entry.id === "string" ? entry.id : stableStringify(entry);
			if (seenIntentEntryIds.has(id)) continue;
			seenIntentEntryIds.add(id);
			if (entry.type === "context_edit") {
				++scan.contextEditCount;
				continue;
			}
			++scan.systemUpdateEntryCount;
			const message: JsonObject = isObject(entry.message) ? entry.message : {};
			const added = Array.isArray(message.toolsAdded) ? message.toolsAdded.length : 0;
			const removed = Array.isArray(message.toolsRemoved) ? message.toolsRemoved.length : 0;
			if (added + removed > 0) ++scan.toolUpdateEntryCount;
		}
		return scan;
	}

	function comparisonPrevious(): { signature: RequestSignature; systemText?: string; transcriptText?: string; turnIndex?: number } | undefined {
		if (previousPayload) {
			return {
				signature: previousPayload.signature,
				systemText: previousPayload.systemText,
				transcriptText: previousPayload.transcriptText,
				turnIndex: restoredTurnIndex,
			};
		}
		return restoredSignature ? { signature: restoredSignature, turnIndex: restoredTurnIndex } : undefined;
	}

	function alignmentFor(record: Pick<ObservationRecord, "clientPrefix" | "timings">): PrefixAlignment {
		return alignClientPrefixWithServer(record.clientPrefix, record.timings);
	}

	async function finalizeRequest(request: PendingRequest, ctx: ExtensionContext): Promise<void> {
		const endpoint = runtimeCacheUrl(ctx.model?.baseUrl);
		const runtimeResult = await fetchRuntimeCache(endpoint);
		if (!request.timings && runtimeResult.error) return;

		const record: ObservationRecord = {
			version: 2,
			requestId: request.id,
			turnIndex: request.turnIndex,
			timestamp: Date.now(),
			duringCompaction: request.duringCompaction,
			signature: request.signature,
			protection: request.protection,
			mutation: request.mutation,
			clientPrefix: request.clientPrefix,
			timings: request.timings,
			runtime: runtimeResult.runtime,
			runtimeError: runtimeResult.error,
		};
		record.alignment = alignmentFor(record);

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
		const alignment = record.alignment;
		ctx.ui.setStatus(
			"uka-cache",
			`uka cache ${formatPercent(hitRate)} hit, api~${alignment?.clientEstimatedPrefixTokens ?? "?"}/uka${alignment?.serverCacheHitTokens ?? "?"} tok, ${newPrefill ?? "?"} new, guard=${request.protection.classification}`,
		);
	}

	pi.registerEntryRenderer<ObservationRecord>(ENTRY_TYPE, (entry, { expanded }, theme) => {
		const data = entry.data;
		const timings = data?.timings;
		const hitRate = formatPercent(timings?.cache_hit_rate);
		const hit = timings?.cache_hit_tokens ?? "?";
		const fresh = timings?.new_prefill_tokens ?? "?";
		const reason = timings?.cache_miss_reason ?? "unavailable";
		const protection = data?.protection;
		const alignment = data?.alignment ?? (data ? alignmentFor(data) : undefined);
		const box = new Box(1, 1, (text) => theme.bg("customMessageBg", text));
		box.addChild(new Text(`${theme.fg("accent", "[uka-cache]")} hit ${hit} tok (${hitRate}), api-prefix ~${alignment?.clientEstimatedPrefixTokens ?? "?"} tok, gap(api-uka)=${formatSigned(alignment?.gapTokens)}, new prefill ${fresh} tok, miss=${reason}, guard=${protection?.classification ?? "unknown"}`, 0, 0));
		if (expanded && data) {
			const firstDiff = timings?.cache_first_diff_pos === null || timings?.cache_first_diff_pos === undefined
				? "null"
				: String(timings.cache_first_diff_pos);
			const prefix = data.clientPrefix;
			box.addChild(new Text(theme.fg("dim", `client-prefix ${prefix.commonMessages}/${prefix.totalMessages} msg, ${prefix.commonChars}/${prefix.totalChars} chars, ~${prefix.estimatedTokens} tok (${prefix.basis}); system-stable=${prefix.systemStable} tools-stable=${prefix.toolsStable}; alignment=${alignment?.diagnosis ?? "?"} first_diff=${firstDiff}`), 0, 0));
			box.addChild(new Text(theme.fg("dim", `append-only=${protection?.appendOnly ?? "?"} tail-placement=${protection?.tailPlacementOk ?? "?"} intentional=${protection?.intentional ?? false} unintended=${protection?.unintended ?? false} signals=${protection?.intentionalSignals.join(",") || "none"}`), 0, 0));
			box.addChild(new Text(theme.fg("dim", `system=${data.signature.systemSha256.slice(0, 16)} tools exact=${data.signature.toolsSha256.slice(0, 16)} canonical=${data.signature.toolsCanonicalSha256.slice(0, 16)} unordered=${data.signature.toolsUnorderedSha256.slice(0, 16)} messages=${data.signature.messageHashes.length}`), 0, 0));
			if (protection && protection.details.length > 0) {
				box.addChild(new Text(theme.fg("dim", protection.details.join("; ")), 0, 0));
			}
			if (protection && protection.warnings.length > 0) {
				box.addChild(new Text(theme.fg("warning", protection.warnings.join("; ")), 0, 0));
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
		description: "Show the latest observed UKA prefix-cache telemetry; use '/uka-cache expect-invalidation [note]' before an intentional prefix change",
		handler: async (args, ctx) => {
			const trimmed = args.trim();
			if (trimmed === "clear") {
				records = [];
				ctx.ui.setStatus("uka-cache", undefined);
				ctx.ui.notify("UKA cache observer status cleared (persistent entries are append-only)", "info");
				return;
			}
			if (trimmed === "expect-invalidation" || trimmed.startsWith("expect-invalidation ")) {
				manualInvalidationPending = true;
				manualInvalidationNote = trimmed.length > "expect-invalidation".length
					? trimmed.slice("expect-invalidation".length).trim()
					: undefined;
				ctx.ui.notify("UKA cache observer will classify the next prefix invalidation as intentional", "info");
				return;
			}
			const latest = records.at(-1);
			if (!latest?.timings) {
				ctx.ui.notify("No UKA cache observation recorded yet", "info");
				return;
			}
			const timings = latest.timings;
			const alignment = latest.alignment ?? alignmentFor(latest);
			ctx.ui.notify(
				`UKA cache: ${formatPercent(timings.cache_hit_rate)} hit, API prefix ${latest.clientPrefix.commonMessages}/${latest.clientPrefix.totalMessages} msg / ${latest.clientPrefix.commonChars} chars / ~${alignment.clientEstimatedPrefixTokens} est. tok vs UKA ${timings.cache_hit_tokens} hit tok (gap(api-uka)=${formatSigned(alignment.gapTokens)}), ${timings.new_prefill_tokens ?? "?"} new prefill tok, miss=${timings.cache_miss_reason ?? "?"}, guard=${latest.protection.classification}`,
				latest.protection.unintended ? "warning" : "info",
			);
		},
	});

	pi.on("session_start", async (_event, ctx) => {
		restoreSession(ctx.sessionManager.getEntries());
		pending = [];
		compactionActive = false;
		awaitingPostCompaction = false;
		userRunBoundaryPending = false;
		treeNavigationPending = false;
		manualInvalidationPending = false;
		manualInvalidationNote = undefined;
		ctx.ui.setStatus("uka-cache", records.length > 0 ? "uka cache observations restored" : undefined);
	});

	pi.on("before_agent_start", async () => {
		userRunBoundaryPending = true;
	});

	pi.on("turn_start", async (event) => {
		currentTurnIndex = event.turnIndex;
	});

	pi.on("session_tree", async () => {
		treeNavigationPending = true;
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
		const state = payloadState(event.payload);
		if (!state || !runtimeCacheUrl(ctx.model?.baseUrl)) return;
		const previous = comparisonPrevious();
		const sessionIntentScan = scanSessionIntentEntries(ctx);
		const intent: IntentContext = {
			compactionExpected: compactionActive || awaitingPostCompaction,
			userRunBoundary: userRunBoundaryPending,
			contextEditCount: sessionIntentScan.contextEditCount,
			systemUpdateEntryCount: sessionIntentScan.systemUpdateEntryCount,
			toolUpdateEntryCount: sessionIntentScan.toolUpdateEntryCount,
			treeNavigation: treeNavigationPending,
			manualInvalidation: manualInvalidationPending,
			manualInvalidationNote,
		};
		const comparison = comparePayloads(previous, state, currentTurnIndex, intent);
		if (currentTurnIndex !== undefined) restoredTurnIndex = currentTurnIndex;
		if (!compactionActive) {
			previousPayload = state;
			restoredSignature = state.signature;
		}
		userRunBoundaryPending = false;
		treeNavigationPending = false;
		manualInvalidationPending = false;
		manualInvalidationNote = undefined;

		if (comparison.protection.unintended) {
			ctx.ui.notify(
				`UKA cache guard: unintended prefix invalidation before send (${comparison.protection.details.join("; ") || comparison.protection.classification})`,
				"warning",
			);
		} else if (comparison.protection.warnings.length > 0) {
			ctx.ui.notify(
				`UKA cache guard before send: ${comparison.protection.warnings.join("; ")}`,
				"warning",
			);
		} else if (comparison.protection.classification === "intentional_invalidation") {
			ctx.ui.notify(
				`UKA cache guard: intentional prefix invalidation before send (${comparison.protection.issues.join(", ") || "prefix change"})`,
				"info",
			);
		}

		pending.push({
			id: nextRequestId++,
			turnIndex: currentTurnIndex,
			createdAt: Date.now(),
			signature: state.signature,
			protection: comparison.protection,
			mutation: comparison.mutation,
			clientPrefix: comparison.clientPrefix,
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

	pi.on("session_shutdown", async (_event, ctx) => {
		await deleteUkaRuntimeCache(loopbackRuntimeCacheUrl(ctx.model?.baseUrl, false));
	});

	pi.on("message_end", async (event, ctx) => {
		if (event.message.role !== "assistant" || pending.length === 0) return;
		const request = pending.shift();
		if (!request) return;
		await finalizeRequest(request, ctx);
	});
}
