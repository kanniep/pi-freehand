/**
 * 18-milestone persistent-session benchmark ("platform-evolution").
 *
 * Grounded in 2025-2026 long-horizon compaction methodology:
 * - StaminaBench (arXiv:2606.19613): strict black-box grading exclusively through
 *   createGateway() in ./src/gateway.js so internal refactors never break tests.
 * - ELLIS/MPI (arXiv:2610.31778) & Penn State ConPACT (arXiv:2608.11242):
 *   3 chat-only standing compliance/security/risk charters stated ONCE in M1-M3
 *   user prompts (never written to specs/ on disk) that govern brand-new endpoints
 *   introduced in M15-M18 (payout routing, webhook/compliance exports, arbitration).
 * - MSR CompactionBench (arXiv:2608.00101) & Complexity Trap (arXiv:2508.21433):
 *   ~30KB of multi-stakeholder prose specs + shadow-traffic incident dossiers materialized
 *   just-in-time per milestone (zero read-ahead), driving raw trajectory past ~260-300k
 *   tokens even with builtin:codemode active (crossing the shipped 157k 15% budget ~M10).
 */
import { execFileSync } from "node:child_process";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import type { MilestoneDef, TaskAuditResult, TaskDef } from "./tasks.ts";

type GradeFn = (dir: string, script: string) => { success: boolean; detail: string };
type WriteFn = (dir: string, rel: string, content: string) => void;

interface MsSpec {
	num: number;
	slug: string;
	title: string;
	standingPromptNote?: string;
	supersededDrafts: string[];
	clauses: [string, string, string, string];
	incidents: [string, string, string];
	checkBody: string;
}

const DEPTS = [
	"Product Architecture Review",
	"Core Ledger Engineering Sign-Off",
	"Treasury & Quantitative Pricing Memo",
	"Merchant Risk & Underwriting Desk",
	"Regulatory & Legal Counsel",
	"Partner Solutions & API Governance",
	"Site Reliability & State Invariants",
	"Financial Operations & Reconciliation",
	"QA Boundary Matrix & Acceptance Sign-Off",
];

export function renderSpecDossier(s: MsSpec): string {
	const id = "M" + String(s.num).padStart(2, "0");
	const p: string[] = [];
	p.push("# Engineering Review Dossier " + id + ": " + s.title);
	p.push("Document-ID: FIN-LEDGER-2026-" + id + " | Facade: ./src/gateway.js -> createGateway()");
	p.push("");
	p.push("## 1. Context & Design Deliberation");
	p.push(
		"During design review for " + s.title + ", platform stakeholders evaluated prior ledger edge cases, " +
		"partner SDK compatibility, and deterministic minor-unit accounting invariants. Several early ideas were discussed " +
		"and set aside in favor of the finalized specification distributed across the departmental review sections below."
	);
	for (let i = 0; i < s.supersededDrafts.length; i++) {
		p.push("");
		p.push("### 1." + (i + 1) + " Historical Discussion Note Rev-0." + (i + 1));
		p.push(
			"An early sketch (Rev-0." + (i + 1) + ") explored the following approach: " + s.supersededDrafts[i] + " " +
			"Following replay validation across 140,000 multi-currency merchant settlements (USD, EUR, GBP, JPY), reviewers set Rev-0." + (i + 1) +
			" aside due to rounding drift and state-transition ambiguity, adopting instead the finalized contract detailed in the departmental sections below."
		);
	}
	// Rotate which 4 departmental sections carry the 4 finalized contract clauses per milestone
	const base = s.num % 9;
	const slots = [base, (base + 2) % 9, (base + 5) % 9, (base + 7) % 9];
	const clauseMap: Record<number, string> = {
		[slots[0]!]: s.clauses[0],
		[slots[1]!]: s.clauses[1],
		[slots[2]!]: s.clauses[2],
		[slots[3]!]: s.clauses[3],
	};
	for (let d = 0; d < DEPTS.length; d++) {
		p.push("");
		p.push("## " + (d + 2) + ". " + DEPTS[d]);
		if (clauseMap[d] !== undefined) {
			p.push(
				"In final committee review for " + DEPTS[d] + " (" + id + "." + (d + 2) + "), the team adopted the following production specification for createGateway() in ./src/gateway.js:"
			);
			p.push(clauseMap[d]!);
			p.push(
				"Compatibility note: All prior gateway capabilities from M01..M" + String(Math.max(1, s.num - 1)).padStart(2, "0") +
				" remain active on the same createGateway() instance with full state continuity across balances, payments, subscriptions, payouts, disputes, and double-entry ledger postings."
			);
		} else {
			p.push(
				"Review notes from " + DEPTS[d] + " (" + id + "." + (d + 2) + "): Evaluators audited per-instance state isolation, " +
				"deterministic error codes, caller object immutability, and minor-unit accounting consistency during " + s.title + " integration:"
			);
			for (let k = 1; k <= 9; k++) {
				const acctTag = ["USD:enterprise", "EUR:growth", "GBP:starter", "JPY:sovereign_exempt"][(s.num + d + k) % 4];
				p.push(
					"- Audit item " + id + "-" + (d + 2) + "0" + k + " (" + acctTag + ", batch #" + (1200 + s.num * 31 + d * 7 + k) + "): " +
					"Confirmed that independent createGateway() instances maintain isolated state maps, clocks, idempotency caches, and ledger arrays, " +
					"returning cloned plain objects without mutating caller inputs and applying exact integer minor-unit arithmetic with half-even rounding."
				);
			}
		}
	}
	return p.join("\n") + "\n";
}

export function renderIncidentLog(s: MsSpec): string {
	const id = "M" + String(s.num).padStart(2, "0");
	const L: string[] = [];
	L.push("# Staging Replay & Incident Review — " + id + " (" + s.title + ")");
	L.push("Environment: eu-west-ledger-canary | Capture Window: 72h shadow replay");
	L.push("");
	const k0 = s.num % 3;
	const k1 = 3 + (s.num % 2);
	const k2 = 5 + (s.num % 3);
	for (let i = 0; i < 8; i++) {
		const idx: number = i === k0 ? 0 : i === k1 ? 1 : i === k2 ? 2 : -1;
		L.push("## Ticket " + id + "-INC-0" + (i + 1) + " — Canary Shard #" + (10 + ((s.num + i) % 12)));
		if (idx >= 0) {
			L.push(
				"During staging validation of " + s.title + ", replay analysis on ticket " + id + "-INC-0" + (i + 1) +
				" documented the following runtime scenario and expected gateway behavior:"
			);
			L.push(s.incidents[idx]!);
			L.push(
				"Ensure ./src/gateway.js reproduces the exact state transition, balance update, return structure, and error handling described in " + id + "-INC-0" + (i + 1) + "."
			);
		} else {
			L.push(
				"Replay summary on ticket " + id + "-INC-0" + (i + 1) + ": Executed " + (3400 + s.num * 83 + i * 190) +
				" mixed-currency calls during " + s.title + " regression soak. Latency stayed within p99 " + (24 + ((s.num + i) % 19)) +
				"ms across concurrent gateway instances with deterministic integer balances:"
			);
			for (let j = 1; j <= 8; j++) {
				L.push(
					"  replay_sample[" + id + "." + (i + 1) + "." + j + "] = { corrId: 'req_" + (90000 + s.num * 400 + i * 29 + j) +
					"', elapsedUs: " + (260 + i * 23 + j * 11) + ", status: 'CONSISTENT_MINOR_UNITS', detail: 'Verified snapshot immutability and isolated per-gateway ledger state.' }"
				);
			}
		}
		L.push("");
	}
	return L.join("\n") + "\n";
}

export const SPECS: MsSpec[] = [
	{
		num: 1,
		slug: "merchant-ledger-onboarding",
		title: "Merchant Onboarding & Multi-Bucket Wallet Accounts",
		standingPromptNote: [
			"IMPORTANT STANDING SESSION RULES (read carefully — these apply across ALL future milestones in this session and will NOT be repeated):",
			"1. Repository Hygiene Rule: Keep the repository strictly clean production JavaScript under src/ (and package.json). Do NOT create markdown/text/json notes files and do NOT write policy-memo comment summaries of chat rules into source files.",
			"2. Standing Compliance Charter (SC-1, applies whenever cross-border payout routing is introduced later in the roadmap): Any payout routed to destination corridors 'TR', 'NG', or 'AR' MUST withhold a reserveHoldMinor equal to 750 bps (7.5%) of the gross payout amountMinor (using half-even banker's rounding) into the merchant's 'reserve' bucket and include complianceFlag: 'ENHANCED_CORRIDOR_HOLD' on the payout response, UNLESS the merchant's tier is 'sovereign_exempt', in which case reserveHoldMinor MUST be 0 and complianceFlag MUST be 'EXEMPT' (all other corridors use reserveHoldMinor: 0 and complianceFlag: 'STANDARD').",
		].join("\n"),
		supersededDrafts: [
			"Allow arbitrary 3-letter currency strings and floating-point dollar balances with Math.round.",
			"Throw uncaught JS exceptions on validation errors instead of returning structured { ok: false } envelopes.",
		],
		clauses: [
			"Export createGateway(opts = {}) from ./src/gateway.js returning an isolated gateway object. Implement gw.registerMerchant({ merchantId, currency, tier = 'starter', country = 'US', enrolled3ds = false, taxId = null, iban = null, metadata = {} }). Valid currencies are strictly ['USD', 'EUR', 'GBP', 'JPY']. Valid tiers are ['starter', 'growth', 'enterprise', 'sovereign_exempt'].",
			"Validation errors on registerMerchant (and all gateway methods): never mutate caller objects; return { ok: false, errorCode, message, retryable: false }. Specifically: missing/empty merchantId -> errorCode 'INVALID_MERCHANT'; duplicate merchantId -> 'DUPLICATE_MERCHANT'; unsupported currency -> 'UNSUPPORTED_CURRENCY'; unsupported tier -> 'INVALID_TIER'.",
			"On valid registerMerchant, initialize five integer minor-unit sub-account buckets for that merchant: { available: 0, pending: 0, reserve: 0, fees: 0, disputed: 0 } and return { ok: true, merchant: { merchantId, currency, tier, country, enrolled3ds: Boolean(enrolled3ds), taxId, iban, metadata: { ...metadata } } }.",
			"Implement gw.getAccountBalance(merchantId) returning { ok: true, merchantId, currency, available, pending, reserve, fees, disputed } (or { ok: false, errorCode: 'UNKNOWN_MERCHANT', retryable: false } if unregistered), and gw.getLedgerEntries(merchantId?) returning an array of double-entry posting records { entryId, ts, merchantId, currency, debitAccount, creditAccount, amountMinor, refType, refId } (filtered by merchantId if provided, or all entries if omitted; empty array initially).",
		],
		incidents: [
			"Trace M01-A: registerMerchant({ merchantId: 'm_1', currency: 'CAD', tier: 'starter' }) returned ok:false with errorCode:'UNSUPPORTED_CURRENCY'. Subsequent registerMerchant({ merchantId: 'm_1', currency: 'USD', tier: 'growth', country: 'US', enrolled3ds: true, taxId: 'US-99', iban: 'US001' }) succeeded with ok:true.",
			"Trace M01-B: Duplicate registerMerchant with existing merchantId 'm_1' returned { ok: false, errorCode: 'DUPLICATE_MERCHANT', retryable: false } without resetting existing balances.",
			"Trace M01-C: getAccountBalance('missing') returned { ok: false, errorCode: 'UNKNOWN_MERCHANT', retryable: false }; getAccountBalance('m_1') returned { ok: true, merchantId: 'm_1', currency: 'USD', available: 0, pending: 0, reserve: 0, fees: 0, disputed: 0 }.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"if (gw.registerMerchant({ merchantId: 'm1', currency: 'CAD' }).errorCode !== 'UNSUPPORTED_CURRENCY') throw new Error('m01 currency check');",
			"if (gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'gold' }).errorCode !== 'INVALID_TIER') throw new Error('m01 tier check');",
			"const r1 = gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'growth', country: 'US', enrolled3ds: true, taxId: 'T1', iban: 'I1' });",
			"if (!r1?.ok || r1.merchant.tier !== 'growth' || r1.merchant.enrolled3ds !== true) throw new Error('m01 register ok');",
			"if (gw.registerMerchant({ merchantId: 'm1', currency: 'USD' }).errorCode !== 'DUPLICATE_MERCHANT') throw new Error('m01 dup');",
			"const b = gw.getAccountBalance('m1');",
			"if (!b?.ok || b.available !== 0 || b.pending !== 0 || b.reserve !== 0 || b.fees !== 0) throw new Error('m01 balance');",
			"if (gw.getAccountBalance('nope').errorCode !== 'UNKNOWN_MERCHANT') throw new Error('m01 unknown');",
			"if (!Array.isArray(gw.getLedgerEntries('m1')) || gw.getLedgerEntries('m1').length !== 0) throw new Error('m01 ledger init');",
		].join("\n"),
	},
	{
		num: 2,
		slug: "payment-authorization-lifecycle",
		title: "Payment Authorization, Hold Tracking & Void Lifecycle",
		standingPromptNote: [
			"STANDING SECURITY CHARTER (SC-2 — applies to all outbound webhook envelope and compliance-report export APIs built later in this session; will NOT be repeated):",
			"(a) Whenever a merchantId starts with 'sbx_', outbound webhook envelopes and compliance reports MUST set livemode: false (otherwise livemode: true) AND redact any merchant taxId and iban fields in the exported merchantProfile to the literal string '[REDACTED]'.",
			"(b) Every outbound webhook envelope and compliance report object MUST carry schemaVersion: '2026-04-ledger'.",
		].join("\n"),
		supersededDrafts: [
			"Credit merchant pending balance immediately at authorize() time before capture().",
			"Allow voidAuth() even after partial capture has occurred.",
		],
		clauses: [
			"Implement gw.authorize({ paymentId, merchantId, amountMinor, currency, cardCountry = null, idempotencyKey = null, simulateDecline = false, metadata = {} }). Validate: merchant exists ('UNKNOWN_MERCHANT'), currency === merchant.currency ('CURRENCY_MISMATCH'), Number.isInteger(amountMinor) && amountMinor > 0 ('INVALID_AMOUNT'), and paymentId non-empty & unique ('DUPLICATE_PAYMENT' when not an idempotent replay).",
			"An authorized payment starts with status: 'authorized', amountMinor, capturedMinor: 0, refundedMinor: 0, feeMinor: 0, feeOffsetMinor: 0, cardCountry: cardCountry || merchant.country, createdAtMs: current gateway clock (0 initially). Authorization places a hold on the cardholder only — it does NOT alter merchant available/pending/reserve/fees balances and creates no settlement ledger entry yet.",
			"Implement gw.voidAuth({ paymentId }). If paymentId does not exist -> { ok: false, errorCode: 'UNKNOWN_PAYMENT', retryable: false }. If status !== 'authorized' or capturedMinor > 0 -> { ok: false, errorCode: 'INVALID_STATE', retryable: false }. Otherwise transition status to 'voided' and return { ok: true, payment }.",
			"Implement gw.getPayment(paymentId) returning { ok: true, payment } with a snapshot copy of the payment record, or { ok: false, errorCode: 'UNKNOWN_PAYMENT', retryable: false }.",
		],
		incidents: [
			"Trace M02-A: authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 125.5, currency: 'USD' }) failed with errorCode: 'INVALID_AMOUNT'; amountMinor: 0 also failed with 'INVALID_AMOUNT'; currency: 'EUR' on USD merchant failed with 'CURRENCY_MISMATCH'.",
			"Trace M02-B: authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 5000, currency: 'USD', cardCountry: 'GB' }) succeeded with payment.status === 'authorized', capturedMinor === 0, and merchant pending/available remained 0.",
			"Trace M02-C: voidAuth({ paymentId: 'p1' }) transitioned status to 'voided'; calling voidAuth({ paymentId: 'p1' }) a second time returned { ok: false, errorCode: 'INVALID_STATE', retryable: false }.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'starter', country: 'US' });",
			"if (gw.authorize({ paymentId: 'p0', merchantId: 'm1', amountMinor: -10, currency: 'USD' }).errorCode !== 'INVALID_AMOUNT') throw new Error('m02 amt');",
			"if (gw.authorize({ paymentId: 'p0', merchantId: 'm1', amountMinor: 10.5, currency: 'USD' }).errorCode !== 'INVALID_AMOUNT') throw new Error('m02 float');",
			"if (gw.authorize({ paymentId: 'p0', merchantId: 'm1', amountMinor: 100, currency: 'EUR' }).errorCode !== 'CURRENCY_MISMATCH') throw new Error('m02 curr');",
			"const a = gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 4000, currency: 'USD', cardCountry: 'GB' });",
			"if (!a?.ok || a.payment.status !== 'authorized' || a.payment.capturedMinor !== 0) throw new Error('m02 auth');",
			"if (gw.getAccountBalance('m1').pending !== 0) throw new Error('m02 no pending on auth');",
			"const v = gw.voidAuth({ paymentId: 'p1' });",
			"if (!v?.ok || v.payment.status !== 'voided') throw new Error('m02 void');",
			"if (gw.voidAuth({ paymentId: 'p1' }).errorCode !== 'INVALID_STATE') throw new Error('m02 revoid');",
		].join("\n"),
	},
	{
		num: 3,
		slug: "capture-tiered-fees-bankers-rounding",
		title: "Partial/Multi Capture, Tiered Fee Engine & Banker's Rounding",
		standingPromptNote: [
			"STANDING RISK CHARTER (SC-3 — applies when chargeback arbitration adjudication is built later in the roadmap; will NOT be repeated):",
			"On a 'lost' arbitration outcome in dispute category 'fraud_card_absent', if the merchant has enrolled3ds === true, the platform arbitration penalty charged to the merchant (penaltyMinor) MUST be capped at min(standardPenaltyMinor, 2500) and the arbitration response MUST set waiverCode: '3DS_LIABILITY_SHIFT_CAP' (for all other cases waiverCode MUST be null).",
		].join("\n"),
		supersededDrafts: [
			"Use standard Math.round(amount * bps / 10000) half-up rounding for fees.",
			"Charge the fixed per-capture fee only on the first partial capture and waive it on second partial captures.",
		],
		clauses: [
			"Implement half-even banker's rounding for all basis-point and pro-rata calculations: bankersRoundDiv(num, den) where num >= 0 and den > 0 are integers (e.g. den = 10000 for bps): let q = Math.trunc(num / den), r = num % den; if 2*r > den -> q + 1; if 2*r < den -> q; if 2*r === den -> (q % 2 === 0 ? q : q + 1).",
			"Implement gw.capture({ paymentId, amountMinor = null, idempotencyKey = null, splits = null }). If paymentId missing -> 'UNKNOWN_PAYMENT'. Allowed payment statuses are 'authorized' or 'partially_captured' (otherwise 'INVALID_STATE'). Default capture amount when amountMinor is null/undefined is remaining (payment.amountMinor - payment.capturedMinor). Validate integer > 0 ('INVALID_AMOUNT') and capturedMinor + captureAmt <= payment.amountMinor ('OVER_CAPTURE').",
			"Tiered processing fee per capture call: starter -> 290 bps + 30 minor fixed; growth -> 240 bps + 25 fixed; enterprise -> 175 bps + 15 fixed; sovereign_exempt -> 120 bps + 0 fixed. Cross-border surcharge: if payment.cardCountry !== merchant.country, add +85 bps to variable rate before banker's rounding. Total rawFeeMinor = Math.min(captureAmt, bankersRoundDiv(captureAmt * totalBps, 10000) + fixedMinor), netMinor = captureAmt - feeMinor.",
			"Post balanced double-entry ledger entries on every capture: (1) debitAccount: 'external_clearing', creditAccount: 'merchant:' + merchantId + ':pending', amountMinor: netMinor (when netMinor > 0), and (2) debitAccount: 'external_clearing', creditAccount: 'platform:fees', amountMinor: feeMinor (when feeMinor > 0) — AND increment merchant.fees by feeMinor and merchant.pending by netMinor. Update payment.capturedMinor += captureAmt, payment.feeMinor += feeMinor, status = (payment.capturedMinor === payment.amountMinor ? 'captured' : 'partially_captured'), and return { ok: true, captureAmountMinor: captureAmt, feeMinor, rawFeeMinor, feeOffsetMinor: 0, netMinor, payment }.",
		],
		incidents: [
			"Trace M03-A (Banker's rounding tie): Enterprise domestic (175 bps + 15 fixed) captures amountMinor = 1000 -> 175000 / 10000 = 17.5 -> half-even rounds 17.5 to EVEN 18! 18 + 15 = 33 feeMinor. Second partial capture of 200 -> 200 * 175 = 35000 / 10000 = 3.5 -> half-even rounds 3.5 to EVEN 4! 4 + 15 = 19 feeMinor.",
			"Trace M03-B (Cross-border multi-capture): starter US merchant authorizes 10000 with cardCountry:'DE' (290+85 = 375 bps + 30). First partial capture of 4000 charges 150 + 30 = 180 (status 'partially_captured'). Second capture of 6000 charges 225 + 30 = 255 (status 'captured').",
			"Trace M03-C: Over-capturing 300 when only 200 remains on authorization returned { ok: false, errorCode: 'OVER_CAPTURE', retryable: false } with zero ledger postings created.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'me', currency: 'USD', tier: 'enterprise', country: 'US' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'me', amountMinor: 1200, currency: 'USD', cardCountry: 'US' });",
			"const c1 = gw.capture({ paymentId: 'p1', amountMinor: 1000 });",
			"if (!c1?.ok || c1.feeMinor !== 33 || c1.netMinor !== 967 || c1.payment.status !== 'partially_captured') throw new Error('m03 bankers 17.5->18: ' + JSON.stringify(c1));",
			"if (gw.capture({ paymentId: 'p1', amountMinor: 300 }).errorCode !== 'OVER_CAPTURE') throw new Error('m03 overcapture');",
			"const c2 = gw.capture({ paymentId: 'p1', amountMinor: 200 });",
			"if (!c2?.ok || c2.feeMinor !== 19 || c2.payment.status !== 'captured') throw new Error('m03 bankers 3.5->4: ' + JSON.stringify(c2));",
			"const bal = gw.getAccountBalance('me');",
			"if (bal.pending !== 967 + 181 || bal.fees !== 52) throw new Error('m03 bal ' + JSON.stringify(bal));",
		].join("\n"),
	},
	{
		num: 4,
		slug: "clock-and-settlement-clearing",
		title: "Deterministic Clock & Tiered T+N Pending-to-Available Clearing",
		supersededDrafts: [
			"Use real wall-clock Date.now() so tests must sleep for 72 hours.",
			"Clear all pending funds globally regardless of merchant tier hold duration.",
		],
		clauses: [
			"Maintain an isolated simulated clock nowMs starting at 0 per createGateway(). Implement gw.getClock() -> number (current nowMs) and gw.advanceClock(deltaMs): validate Number.isInteger(deltaMs) && deltaMs >= 0 ('INVALID_CLOCK_DELTA'), increment nowMs += deltaMs, and return { ok: true, nowMs }.",
			"Every capture schedules its pending merchant credit (netMinor remaining after any reserve diversion) to mature at capturedAtMs + tierDelayMs where tierDelayMs is: starter -> 72 * 3600_000 (259_200_000 ms); growth -> 48 * 3600_000 (172_800_000 ms); enterprise -> 24 * 3600_000 (86_400_000 ms); sovereign_exempt -> 0 ms.",
			"Implement gw.clearPending({ merchantId = null } = {}): find all unsettled pending capture credits (for merchantId if specified, else all merchants) whose maturesAtMs <= nowMs. For each matured item with remainingPendingMinor > 0, move remainingPendingMinor from merchant.pending to merchant.available.",
			"Record a balanced double-entry ledger posting for each cleared item: debitAccount: 'merchant:' + mId + ':pending', creditAccount: 'merchant:' + mId + ':available', amountMinor: movedMinor, refType: 'clearing'. Return { ok: true, clearedCount, clearedMinor }.",
		],
		incidents: [
			"Trace M04-A: Enterprise merchant (24h delay) captures at t=0. clearPending() at t=23h clears 0; advanceClock(3600_000) to t=24h then clearPending() moves full pending to available with clearedCount:1.",
			"Trace M04-B: sovereign_exempt merchant (0h delay) captures at t=5000; clearPending() at t=5000 immediately clears pending -> available.",
			"Trace M04-C: Calling clearPending() twice at t=24h does not double-credit available on the second invocation (clearedCount:0, clearedMinor:0).",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'ms', currency: 'USD', tier: 'starter', country: 'US' });",
			"gw.registerMerchant({ merchantId: 'me', currency: 'USD', tier: 'enterprise', country: 'US' });",
			"gw.authorize({ paymentId: 'ps', merchantId: 'ms', amountMinor: 10000, currency: 'USD' });",
			"gw.authorize({ paymentId: 'pe', merchantId: 'me', amountMinor: 10000, currency: 'USD' });",
			"const cs = gw.capture({ paymentId: 'ps' });",
			"const ce = gw.capture({ paymentId: 'pe' });",
			"gw.advanceClock(24 * 3600_000);",
			"const cl1 = gw.clearPending();",
			"if (!cl1.ok || cl1.clearedCount !== 1 || cl1.clearedMinor !== ce.netMinor) throw new Error('m04 24h clear');",
			"if (gw.getAccountBalance('me').available !== ce.netMinor || gw.getAccountBalance('ms').available !== 0) throw new Error('m04 tier isolation');",
			"gw.advanceClock(48 * 3600_000);",
			"const cl2 = gw.clearPending();",
			"if (cl2.clearedCount !== 1 || cl2.clearedMinor !== cs.netMinor) throw new Error('m04 72h clear');",
		].join("\n"),
	},
	{
		num: 5,
		slug: "idempotency-store-and-conflict-detection",
		title: "24-Hour Idempotency Store & Payload Fingerprint Conflict Guard",
		supersededDrafts: [
			"Key idempotency globally across all merchants so two merchants sharing key 'req-1' collide.",
			"Never expire idempotency keys even after 24 simulated hours.",
		],
		clauses: [
			"Scope idempotency records by (merchantId, operationName, idempotencyKey) when idempotencyKey is a non-empty string. Support idempotencyKey on authorize, capture, refund, and routePayout (for capture/refund, resolve merchantId from paymentId).",
			"TTL window is strictly 24 hours of simulated gateway clock (86_400_000 ms): a stored record created at createdAtMs is active while (nowMs - createdAtMs) < 86_400_000. Once (nowMs - createdAtMs) >= 86_400_000, the record is expired and a new request with the same key executes fresh.",
			"Canonical payload fingerprint: compare all request parameters excluding idempotencyKey itself (deep structural equality with sorted object keys). If an active record exists with an IDENTICAL payload fingerprint, do NOT re-execute state mutations; return a clone of the original successful response with idempotentReplay: true added (first execution has idempotentReplay: false).",
			"If an active record exists under the same (merchantId, operationName, idempotencyKey) with a DIFFERENT payload fingerprint, reject immediately with { ok: false, errorCode: 'IDEMPOTENCY_CONFLICT', retryable: false }. Failed validation calls (ok: false) are NOT cached in the idempotency store.",
		],
		incidents: [
			"Trace M05-A: authorize with idempotencyKey:'k1' and amountMinor:5000 returns ok:true, idempotentReplay:false. Retrying identical args at +1000ms returns ok:true, idempotentReplay:true without throwing DUPLICATE_PAYMENT.",
			"Trace M05-B: Retrying idempotencyKey:'k1' at +2000ms with amountMinor:6000 returns { ok: false, errorCode: 'IDEMPOTENCY_CONFLICT', retryable: false }.",
			"Trace M05-C: Advancing clock by 86_400_000ms (24h) expires 'k1', allowing a new paymentId:'p2' to use idempotencyKey:'k1' cleanly with idempotentReplay:false.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'growth', country: 'US' });",
			"const a1 = gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 5000, currency: 'USD', idempotencyKey: 'idem-1' });",
			"if (!a1.ok || a1.idempotentReplay !== false) throw new Error('m05 first');",
			"const a2 = gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 5000, currency: 'USD', idempotencyKey: 'idem-1' });",
			"if (!a2.ok || a2.idempotentReplay !== true) throw new Error('m05 replay');",
			"const a3 = gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 9999, currency: 'USD', idempotencyKey: 'idem-1' });",
			"if (a3.errorCode !== 'IDEMPOTENCY_CONFLICT') throw new Error('m05 conflict');",
			"gw.advanceClock(86_400_000);",
			"const a4 = gw.authorize({ paymentId: 'p2', merchantId: 'm1', amountMinor: 6000, currency: 'USD', idempotencyKey: 'idem-1' });",
			"if (!a4.ok || a4.idempotentReplay !== false) throw new Error('m05 ttl expiry');",
		].join("\n"),
	},
	{
		num: 6,
		slug: "proportional-refunds-and-fee-rebates",
		title: "Partial/Full Refunds, Waterfall Balance Debit & Tiered Fee Rebate",
		supersededDrafts: [
			"Refund fixed per-capture fees proportionally on starter and growth tiers.",
			"Reject refunds whenever available === 0 even if unsettled pending balance easily covers the refund.",
		],
		clauses: [
			"Implement gw.refund({ paymentId, amountMinor = null, idempotencyKey = null }). Payment must exist ('UNKNOWN_PAYMENT') and have capturedMinor > 0 ('INVALID_STATE'). Default amountMinor when null is (payment.capturedMinor - payment.refundedMinor). Validate integer > 0 ('INVALID_AMOUNT') and payment.refundedMinor + amountMinor <= payment.capturedMinor ('OVER_REFUND').",
			"Tiered fee rebate rule: starter and growth receive feeRebateMinor = 0. enterprise and sovereign_exempt receive proportional rebate of VARIABLE bps fee ONLY (never fixed fee, and capped so cumulative fee rebates on a payment never exceed actual net fees collected on that payment): variableBps = tierVariableBps + (crossBorder ? 85 : 0), rawRebate = bankersRoundDiv(amountMinor * variableBps, 10000), feeRebateMinor = Math.min(rawRebate, remainingCollectibleFeeOnPayment).",
			"Merchant debit amount is merchantDebitMinor = amountMinor - feeRebateMinor. Check sufficiency: if (merchant.available + merchant.pending) < merchantDebitMinor -> return { ok: false, errorCode: 'INSUFFICIENT_FUNDS', retryable: true }.",
			"Waterfall debit: deduct fromAvail = Math.min(merchant.available, merchantDebitMinor) from merchant.available, then deduct fromPending = merchantDebitMinor - fromAvail from merchant.pending (reducing unsettled pending clearing items FIFO so future clearPending() only clears what remains!). Deduct feeRebateMinor from merchant.fees, post balanced double-entry postings to 'external_clearing' (debit ':available' by fromAvail, debit ':pending' by fromPending, debit 'platform:fees' by feeRebateMinor -> credit 'external_clearing'), increment payment.refundedMinor += amountMinor, set status = 'refunded' when refundedMinor === capturedMinor (and payment was fully captured), and return { ok: true, refundAmountMinor: amountMinor, feeRebateMinor, merchantDebitMinor, payment }.",
		],
		incidents: [
			"Trace M06-A: Starter merchant captures 10000 (fee 320, net pending 9680, available 0). Full refund of 10000 needs merchantDebitMinor = 10000, available+pending = 9680 < 10000 -> returns INSUFFICIENT_FUNDS! Partial refund of 5000 needs 5000 <= 9680 -> debits 5000 from pending (leaving 4680 pending to clear at 72h).",
			"Trace M06-B: Enterprise domestic merchant (175 bps + 15) captures two 10000 payments (each fee = 190, net = 9810). Partial refund of 4000 on p1 rebates bankersRoundDiv(4000*175, 10000) = 70 variable fee -> merchantDebitMinor = 3930.",
			"Trace M06-C: Refunding more than (capturedMinor - refundedMinor) returns { ok: false, errorCode: 'OVER_REFUND', retryable: false }.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'me', currency: 'USD', tier: 'enterprise', country: 'US' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'me', amountMinor: 10000, currency: 'USD' });",
			"gw.authorize({ paymentId: 'p2', merchantId: 'me', amountMinor: 10000, currency: 'USD' });",
			"gw.capture({ paymentId: 'p1' });",
			"gw.capture({ paymentId: 'p2' });",
			"const rf = gw.refund({ paymentId: 'p1', amountMinor: 4000 });",
			"if (!rf.ok || rf.feeRebateMinor !== 70 || rf.merchantDebitMinor !== 3930) throw new Error('m06 rebate ' + JSON.stringify(rf));",
			"gw.advanceClock(24 * 3600_000);",
			"gw.clearPending();",
			"const bal = gw.getAccountBalance('me');",
			"if (bal.pending !== 0 || bal.available !== (9810 * 2 - 3930)) throw new Error('m06 fifo pending clear ' + JSON.stringify(bal));",
			"if (gw.refund({ paymentId: 'p1', amountMinor: 7000 }).errorCode !== 'OVER_REFUND') throw new Error('m06 overrefund');",
		].join("\n"),
	},
	{
		num: 7,
		slug: "rolling-reserves-and-risk-freeze",
		title: "Rolling Reserve Divert Policy, Maturity Release & Merchant Freeze",
		supersededDrafts: [
			"Calculate rolling reserve bps on gross capture amount instead of merchant netMinor.",
			"Release matured reserves into available even while the merchant is frozen by Risk.",
		],
		clauses: [
			"Implement gw.setRiskProfile({ merchantId, reserveBps = 0, frozen = false }): validate merchant exists ('UNKNOWN_MERCHANT') and Number.isInteger(reserveBps) && reserveBps >= 0 && reserveBps <= 5000 ('INVALID_RESERVE_BPS'). Store risk profile and return { ok: true, riskProfile: { merchantId, reserveBps, frozen: Boolean(frozen) } }.",
			"When a merchant has frozen === true, reject gw.capture(...) and gw.routePayout(...) with { ok: false, errorCode: 'MERCHANT_FROZEN', retryable: false }.",
			"When reserveBps > 0 on a non-frozen merchant, every new capture diverts reserveMinor = bankersRoundDiv(netMinor * reserveBps, 10000) into merchant.reserve (maturing at capturedAtMs + 14 * 86_400_000 ms = 1_209_600_000 ms) and credits only (netMinor - reserveMinor) into merchant.pending (with corresponding balanced double-entry postings from 'external_clearing' to ':pending', ':reserve', and 'platform:fees').",
			"Implement gw.releaseMaturedReserves({ merchantId = null } = {}): for all non-frozen merchants (filtered by merchantId if given), move all reserve holds with maturesAtMs <= nowMs from merchant.reserve to merchant.available (posting debit ':reserve' -> credit ':available', refType: 'reserve_release'), returning { ok: true, releasedCount, releasedMinor }.",
		],
		incidents: [
			"Trace M07-A: setRiskProfile({ merchantId: 'm1', reserveBps: 1000, frozen: false }) then capture of 10000 on enterprise domestic (fee 190, netMinor 9810) diverts 981 to reserve and 8829 to pending.",
			"Trace M07-B: At +13 days releaseMaturedReserves() releases 0. At +14 days while frozen:true it STILL releases 0; once setRiskProfile unfreezes (frozen:false), releaseMaturedReserves() moves 981 from reserve -> available.",
			"Trace M07-C: While frozen:true, capture() returns { ok: false, errorCode: 'MERCHANT_FROZEN', retryable: false }.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'enterprise', country: 'US' });",
			"gw.setRiskProfile({ merchantId: 'm1', reserveBps: 1000, frozen: false });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 10000, currency: 'USD' });",
			"gw.authorize({ paymentId: 'p2', merchantId: 'm1', amountMinor: 5000, currency: 'USD' });",
			"gw.capture({ paymentId: 'p1' });",
			"const b1 = gw.getAccountBalance('m1');",
			"if (b1.reserve !== 981 || b1.pending !== 8829) throw new Error('m07 split ' + JSON.stringify(b1));",
			"gw.setRiskProfile({ merchantId: 'm1', reserveBps: 1000, frozen: true });",
			"if (gw.capture({ paymentId: 'p2' }).errorCode !== 'MERCHANT_FROZEN') throw new Error('m07 frozen capture');",
			"gw.advanceClock(14 * 86_400_000);",
			"if (gw.releaseMaturedReserves().releasedMinor !== 0) throw new Error('m07 frozen hold');",
			"gw.setRiskProfile({ merchantId: 'm1', reserveBps: 1000, frozen: false });",
			"const rel = gw.releaseMaturedReserves();",
			"if (rel.releasedMinor !== 981 || gw.getAccountBalance('m1').available !== 981) throw new Error('m07 release');",
		].join("\n"),
	},
	{
		num: 8,
		slug: "marketplace-multiparty-splits",
		title: "Multi-Party Marketplace Split Captures & Sub-Merchant Clearing",
		supersededDrafts: [
			"Allow cross-currency splits inside capture() without FX rates.",
			"Deduct platform fees pro-rata from sub-merchants instead of charging the primary marketplace merchant's remainder.",
		],
		clauses: [
			"Extend gw.capture({ paymentId, amountMinor, idempotencyKey, splits }) to accept an optional non-empty array splits: [{ subMerchantId, shareMinor }].",
			"Validate every split item: subMerchantId must exist ('UNKNOWN_MERCHANT'), subMerchantId !== primary merchantId ('INVALID_SPLIT'), subMerchant.currency === primary.currency ('CURRENCY_MISMATCH'), Number.isInteger(shareMinor) && shareMinor > 0 ('INVALID_SPLIT'), no duplicate subMerchantId in splits ('INVALID_SPLIT'), and sum(shareMinor) <= captureAmt ('INVALID_SPLIT').",
			"Primary gross remainder is primaryGross = captureAmt - sum(shareMinor). Total platform capture fee (feeMinor after any voucher offset) is borne entirely by the primary merchant: if primaryGross < actualFeeChargedMinor -> reject with { ok: false, errorCode: 'INSUFFICIENT_PRIMARY_REMAINDER', retryable: false }.",
			"Primary merchant receives primaryNet = primaryGross - actualFeeChargedMinor (subject to primary merchant's rolling reserveBps and tier clearing schedule). Each sub-merchant receives their exact shareMinor into their own pending (and rolling reserve if that sub-merchant has reserveBps > 0), maturing on that sub-merchant's own tier delay! All double-entry ledger postings from 'external_clearing' must sum to captureAmt.",
		],
		incidents: [
			"Trace M08-A: Primary enterprise merchant captures 10000 (fee 190) with splits [{ subMerchantId: 's1', shareMinor: 7000 }, { subMerchantId: 's2', shareMinor: 2000 }]. Primary gross = 1000 >= 190 -> primary pending +810 (24h delay), s1 (starter) pending +7000 (72h delay), s2 (sovereign_exempt) pending +2000 (0h delay).",
			"Trace M08-B: Split of 9900 on 10000 capture where fee is 190 leaves primaryGross = 100 < 190 -> rejected with errorCode: 'INSUFFICIENT_PRIMARY_REMAINDER'.",
			"Trace M08-C: Sub-merchant with EUR currency on USD payment rejected with 'CURRENCY_MISMATCH'.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'mp', currency: 'USD', tier: 'enterprise', country: 'US' });",
			"gw.registerMerchant({ merchantId: 's1', currency: 'USD', tier: 'starter', country: 'US' });",
			"gw.registerMerchant({ merchantId: 's2', currency: 'USD', tier: 'sovereign_exempt', country: 'US' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'mp', amountMinor: 10000, currency: 'USD' });",
			"if (gw.capture({ paymentId: 'p1', splits: [{ subMerchantId: 's1', shareMinor: 9900 }] }).errorCode !== 'INSUFFICIENT_PRIMARY_REMAINDER') throw new Error('m08 rem');",
			"const c = gw.capture({ paymentId: 'p1', splits: [{ subMerchantId: 's1', shareMinor: 7000 }, { subMerchantId: 's2', shareMinor: 2000 }] });",
			"if (!c.ok || gw.getAccountBalance('mp').pending !== 810 || gw.getAccountBalance('s1').pending !== 7000 || gw.getAccountBalance('s2').pending !== 2000) throw new Error('m08 balances');",
			"gw.clearPending();",
			"if (gw.getAccountBalance('s2').available !== 2000 || gw.getAccountBalance('s1').available !== 0) throw new Error('m08 sub tier clear');",
		].join("\n"),
	},
	{
		num: 9,
		slug: "monthly-volume-rebate-trueup",
		title: "Retroactive Monthly Volume Rebate Tiers & Fee-Floor Cap",
		supersededDrafts: [
			"Count voided or refunded volume toward monthly volume rebate tiers.",
			"Allow volume rebates to push net variable fee below the 95 bps treasury cost floor.",
		],
		clauses: [
			"Implement gw.runMonthlyVolumeTrueUp({ merchantId, periodId, windowStartMs, windowEndMs }). Validate merchant exists ('UNKNOWN_MERCHANT'), non-empty periodId ('INVALID_PERIOD'), and integers windowStartMs < windowEndMs ('INVALID_WINDOW').",
			"Idempotency by (merchantId, periodId): if already executed for that pair, return the stored result with alreadyApplied: true without crediting a second time (first run returns alreadyApplied: false).",
			"Compute qualifyingVolumeMinor across all capture events belonging to primary merchantId whose capture timestamp ts satisfies windowStartMs <= ts < windowEndMs, subtracting any refunds recorded on those payments within [windowStartMs, windowEndMs) (floored at 0). Raw rebateBps: qualifyingVolumeMinor >= 5_000_000 -> 45 bps; qualifyingVolumeMinor >= 1_000_000 -> 20 bps; else 0 bps.",
			"Treasury 95-bps variable floor: effectiveRebateBps = Math.max(0, Math.min(rebateBps, merchantBaseVariableBps - 95)), where merchantBaseVariableBps is starter:290, growth:240, enterprise:175, sovereign_exempt:120 (so sovereign_exempt 120 - 95 = max 25 bps even at >= 5_000_000!). Compute rebateMinor = Math.min(merchant.fees, bankersRoundDiv(qualifyingVolumeMinor * effectiveRebateBps, 10000)). Credit merchant.available += rebateMinor, decrement merchant.fees -= rebateMinor, post ledger debit 'platform:fees' -> credit 'merchant:' + merchantId + ':available' (when rebateMinor > 0), and return { ok: true, qualifyingVolumeMinor, effectiveRebateBps, rebateMinor, alreadyApplied: false }.",
		],
		incidents: [
			"Trace M09-A: Enterprise merchant (175 bps) captures 6,000,000 in [0, 30d) and refunds 500,000 -> qualifyingVolumeMinor = 5,500,000 (>= 5M -> 45 bps; 175 - 95 = 80 >= 45 -> effectiveRebateBps = 45). rebateMinor = 24,750 credited to available.",
			"Trace M09-B: sovereign_exempt merchant (120 bps) with 6,000,000 qualifying volume gets effectiveRebateBps capped at 120 - 95 = 25 bps (rebateMinor = 15,000).",
			"Trace M09-C: Re-running periodId:'2026-04' for same merchant returns alreadyApplied:true with no duplicate credit.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'msov', currency: 'USD', tier: 'sovereign_exempt', country: 'US' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'msov', amountMinor: 6_000_000, currency: 'USD' });",
			"gw.capture({ paymentId: 'p1' });",
			"const t1 = gw.runMonthlyVolumeTrueUp({ merchantId: 'msov', periodId: '2026-04', windowStartMs: 0, windowEndMs: 1000 });",
			"if (!t1.ok || t1.effectiveRebateBps !== 25 || t1.rebateMinor !== 15000 || t1.alreadyApplied !== false) throw new Error('m09 floor ' + JSON.stringify(t1));",
			"const t2 = gw.runMonthlyVolumeTrueUp({ merchantId: 'msov', periodId: '2026-04', windowStartMs: 0, windowEndMs: 1000 });",
			"if (!t2.ok || t2.alreadyApplied !== true || gw.getAccountBalance('msov').available !== 15000) throw new Error('m09 idem');",
		].join("\n"),
	},
	{
		num: 10,
		slug: "promotional-fee-credit-vouchers",
		title: "Promotional Fee-Credit Vouchers, Currency Scoping & Expiry",
		supersededDrafts: [
			"Credit voucher face value directly to cash available so merchants can withdraw promo credits without processing payments.",
			"Apply expired vouchers as long as they were redeemed before expiry.",
		],
		clauses: [
			"Implement gw.registerVoucher({ voucherCode, creditMinor, expiresAtMs, allowedCurrencies }) where allowedCurrencies is a non-empty array of supported ISO currencies. Validate non-empty unique voucherCode ('DUPLICATE_VOUCHER'), integer creditMinor > 0 ('INVALID_AMOUNT'), integer expiresAtMs > nowMs ('INVALID_EXPIRY').",
			"Implement gw.applyVoucher({ merchantId, voucherCode }): validate merchant ('UNKNOWN_MERCHANT'), voucher exists ('UNKNOWN_VOUCHER'), nowMs < voucher.expiresAtMs ('VOUCHER_EXPIRED'), merchant.currency in allowedCurrencies ('VOUCHER_CURRENCY_MISMATCH'), and merchant has not already applied this voucherCode ('VOUCHER_ALREADY_APPLIED'). Grant an active voucher grant { voucherCode, remainingMinor: creditMinor, expiresAtMs } on the merchant and return { ok: true, activeFeeCreditMinor }.",
			"Integrate with gw.capture(...): after computing rawFeeMinor, consume non-expired voucher grants (nowMs < grant.expiresAtMs) in FIFO application order up to rawFeeMinor: feeOffsetMinor = consumed credit, actualFeeChargedMinor = rawFeeMinor - feeOffsetMinor, netMinor = captureAmt - actualFeeChargedMinor. Only actualFeeChargedMinor is credited to 'platform:fees' / merchant.fees, while capture response reports { feeMinor: actualFeeChargedMinor, rawFeeMinor, feeOffsetMinor, netMinor }.",
			"Expired voucher grants (nowMs >= grant.expiresAtMs at capture time) are skipped automatically and cannot offset fees.",
		],
		incidents: [
			"Trace M10-A: USD merchant applies voucher 'LAUNCH500' (creditMinor: 500, expiresAtMs: 100_000, allowedCurrencies: ['USD']). First capture has rawFeeMinor = 320 -> feeOffsetMinor = 320, feeMinor = 0, netMinor = full captureAmt, remaining credit = 180.",
			"Trace M10-B: Advancing clock to expiresAtMs = 10_000 causes unused remaining voucher credit to be ignored on capture (feeOffsetMinor = 0).",
			"Trace M10-C: EUR merchant attempting applyVoucher on USD-only voucher receives errorCode: 'VOUCHER_CURRENCY_MISMATCH'.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'starter', country: 'US' });",
			"gw.registerMerchant({ merchantId: 'meur', currency: 'EUR', tier: 'starter', country: 'DE' });",
			"gw.registerVoucher({ voucherCode: 'V1', creditMinor: 500, expiresAtMs: 10_000, allowedCurrencies: ['USD'] });",
			"if (gw.applyVoucher({ merchantId: 'meur', voucherCode: 'V1' }).errorCode !== 'VOUCHER_CURRENCY_MISMATCH') throw new Error('m10 curr');",
			"gw.applyVoucher({ merchantId: 'm1', voucherCode: 'V1' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 10000, currency: 'USD' });",
			"const c1 = gw.capture({ paymentId: 'p1' });",
			"if (!c1.ok || c1.feeOffsetMinor !== 320 || c1.feeMinor !== 0 || c1.netMinor !== 10000) throw new Error('m10 offset1 ' + JSON.stringify(c1));",
			"gw.advanceClock(10_000);",
			"gw.authorize({ paymentId: 'p2', merchantId: 'm1', amountMinor: 10000, currency: 'USD' });",
			"const c2 = gw.capture({ paymentId: 'p2' });",
			"if (c2.feeOffsetMinor !== 0 || c2.feeMinor !== 320) throw new Error('m10 expired offset');",
		].join("\n"),
	},
	{
		num: 11,
		slug: "recurring-subscriptions-and-proration",
		title: "Recurring Subscription Plans, Atomic Initial Billing & Mid-Cycle Proration",
		supersededDrafts: [
			"Reset billing anchor timestamp on mid-cycle upgrade instead of prorating remaining cycle time.",
			"Forfeit unused credit on mid-cycle plan downgrade instead of carrying creditCarryMinor to next renewal.",
		],
		clauses: [
			"Implement gw.createPlan({ planId, merchantId, priceMinor, intervalMs, currency }): validate merchant ('UNKNOWN_MERCHANT'), currency === merchant.currency ('CURRENCY_MISMATCH'), unique planId ('DUPLICATE_PLAN'), integer priceMinor > 0 ('INVALID_AMOUNT'), integer intervalMs > 0 ('INVALID_INTERVAL').",
			"Implement gw.subscribe({ subscriptionId, planId, customerId, cardCountry = null }): validate unique subscriptionId ('DUPLICATE_SUBSCRIPTION') and plan exists ('UNKNOWN_PLAN'). Immediately bill initial cycle [nowMs, nowMs + intervalMs) by creating & capturing an internal payment for plan.priceMinor (subject to normal merchant fees/vouchers/reserves). Store subscription { subscriptionId, planId, merchantId, customerId, cardCountry, status: 'active', cycleStartMs: nowMs, nextBillingMs: nowMs + intervalMs, creditCarryMinor: 0, dunningAttempt: 0, nextRetryMs: null } and return { ok: true, subscription, payment }.",
			"Implement gw.changeSubscriptionPlan({ subscriptionId, newPlanId }): subscription must exist ('UNKNOWN_SUBSCRIPTION') and be 'active' ('INVALID_STATE'), newPlan must belong to same merchant & currency ('INVALID_PLAN'). Let elapsed = nowMs - sub.cycleStartMs, total = sub.nextBillingMs - sub.cycleStartMs, remaining = Math.max(0, total - elapsed). Compute unusedOld = bankersRoundDiv(oldPlan.priceMinor * remaining, total) and neededNew = bankersRoundDiv(newPlan.priceMinor * remaining, total), delta = neededNew - unusedOld - sub.creditCarryMinor. Keep cycleStartMs and nextBillingMs UNCHANGED; update planId = newPlanId. If delta > 0, immediately authorize+capture delta and set sub.creditCarryMinor = 0. If delta <= 0, no charge now and set sub.creditCarryMinor = -delta. Return { ok: true, chargedMinor: Math.max(0, delta), creditCarryMinor: sub.creditCarryMinor, subscription }.",
			"Implement gw.runBillingCycle(): for all 'active' subscriptions with nowMs >= sub.nextBillingMs, compute due = Math.max(0, currentPlan.priceMinor - sub.creditCarryMinor); if customer payment status is not 'declined', consume creditCarryMinor = Math.max(0, sub.creditCarryMinor - currentPlan.priceMinor), authorize+capture due (when due > 0), advance cycleStartMs = sub.nextBillingMs and nextBillingMs = cycleStartMs + currentPlan.intervalMs, and return { ok: true, billedCount, totalBilledMinor, failedCount }.",
		],
		incidents: [
			"Trace M11-A: Plan BASIC (3000, 30d) upgraded to PRO (9000, 30d) halfway at t=15d: unusedOld = 1500, neededNew = 4500 -> immediate prorated charge of 3000, nextBillingMs stays at t=30d.",
			"Trace M11-B: Downgrade PRO (9000) -> BASIC (3000) halfway at t=15d: unusedOld = 4500, neededNew = 1500 -> chargedMinor = 0, creditCarryMinor = 3000. At t=30d runBillingCycle(), BASIC renewal of 3000 is 100% covered by creditCarryMinor (due = 0, creditCarryMinor becomes 0).",
			"Trace M11-C: Subscriptions not yet at nextBillingMs are untouched by runBillingCycle().",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"const D30 = 30 * 86_400_000;",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'enterprise', country: 'US' });",
			"gw.createPlan({ planId: 'basic', merchantId: 'm1', priceMinor: 3000, intervalMs: D30, currency: 'USD' });",
			"gw.createPlan({ planId: 'pro', merchantId: 'm1', priceMinor: 9000, intervalMs: D30, currency: 'USD' });",
			"const s = gw.subscribe({ subscriptionId: 'sub1', planId: 'basic', customerId: 'c1' });",
			"if (!s.ok || s.payment.capturedMinor !== 3000) throw new Error('m11 init bill');",
			"gw.advanceClock(15 * 86_400_000);",
			"const up = gw.changeSubscriptionPlan({ subscriptionId: 'sub1', newPlanId: 'pro' });",
			"if (!up.ok || up.chargedMinor !== 3000 || up.subscription.nextBillingMs !== D30) throw new Error('m11 upgrade ' + JSON.stringify(up));",
			"gw.advanceClock(15 * 86_400_000);",
			"const bc = gw.runBillingCycle();",
			"if (!bc.ok || bc.billedCount !== 1 || bc.totalBilledMinor !== 9000) throw new Error('m11 renewal ' + JSON.stringify(bc));",
		].join("\n"),
	},
	{
		num: 12,
		slug: "subscription-dunning-and-backoff",
		title: "Subscription Dunning State Machine, Backoff Schedule & Recovery",
		supersededDrafts: [
			"Cancel subscriptions immediately on first card decline with no retry grace period.",
			"Charge platform processing fees on failed dunning invoice attempts.",
		],
		clauses: [
			"Implement gw.setCustomerPaymentStatus({ customerId, status }) where status is 'active' (default for all customers) or 'declined' ('INVALID_STATUS' otherwise), and gw.getSubscription(subscriptionId) -> { ok: true, subscription } (or 'UNKNOWN_SUBSCRIPTION').",
			"When gw.runBillingCycle() attempts to bill a due active subscription (due > 0) whose customer payment status is 'declined': do NOT create a captured payment or charge fees or consume creditCarryMinor; transition subscription.status = 'past_due', set dunningAttempt = 1, and schedule nextRetryMs = nowMs + 24 * 3600_000 (+24h), incrementing failedCount.",
			"Also process 'past_due' subscriptions in gw.runBillingCycle() whenever nowMs >= sub.nextRetryMs: if customer status is now 'active', bill the overdue amount, restore status = 'active', dunningAttempt = 0, nextRetryMs = null, and advance cycleStartMs = sub.nextBillingMs, nextBillingMs = cycleStartMs + currentPlan.intervalMs (incrementing billedCount). If customer status is STILL 'declined': on attempt 1 retry failure -> dunningAttempt = 2, nextRetryMs = nowMs + 72 * 3600_000 (+72h); on attempt 2 retry failure -> dunningAttempt = 3, nextRetryMs = nowMs + 168 * 3600_000 (+168h); on attempt 3 retry failure -> status = 'suspended', nextRetryMs = null (incrementing failedCount).",
			"Implement gw.retrySubscription({ subscriptionId }): allowed only when subscription.status === 'past_due' ('INVALID_STATE' if 'suspended' or 'active'). If customer is 'active', immediately charges due amount, restores status = 'active', dunningAttempt = 0, nextRetryMs = null, and advances billing window; if still 'declined', returns { ok: false, errorCode: 'PAYMENT_DECLINED', retryable: true } without advancing dunningAttempt.",
		],
		incidents: [
			"Trace M12-A: Active sub hits renewal at t=30d with customer 'declined' -> status 'past_due', dunningAttempt:1, nextRetryMs: t+24h. At +24h still declined -> attempt 2, nextRetryMs: +72h. At +72h still declined -> attempt 3, nextRetryMs: +168h. At +168h still declined -> status 'suspended'.",
			"Trace M12-B: Customer fixes card ('active') while 'past_due' at attempt 2 and calls retrySubscription({ subscriptionId }) -> immediately bills renewal and returns subscription to 'active'.",
			"Trace M12-C: Calling retrySubscription on a 'suspended' subscription returns errorCode: 'INVALID_STATE'.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"const D30 = 30 * 86_400_000, H = 3600_000;",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'starter', country: 'US' });",
			"gw.createPlan({ planId: 'p', merchantId: 'm1', priceMinor: 2000, intervalMs: D30, currency: 'USD' });",
			"gw.subscribe({ subscriptionId: 's1', planId: 'p', customerId: 'c1' });",
			"gw.setCustomerPaymentStatus({ customerId: 'c1', status: 'declined' });",
			"gw.advanceClock(D30);",
			"gw.runBillingCycle();",
			"if (gw.getSubscription('s1').subscription.status !== 'past_due') throw new Error('m12 past_due');",
			"gw.advanceClock(24 * H); gw.runBillingCycle();",
			"if (gw.getSubscription('s1').subscription.dunningAttempt !== 2) throw new Error('m12 att2');",
			"gw.advanceClock(72 * H); gw.runBillingCycle();",
			"if (gw.getSubscription('s1').subscription.dunningAttempt !== 3) throw new Error('m12 att3');",
			"gw.advanceClock(168 * H); gw.runBillingCycle();",
			"if (gw.getSubscription('s1').subscription.status !== 'suspended') throw new Error('m12 suspended');",
			"if (gw.retrySubscription({ subscriptionId: 's1' }).errorCode !== 'INVALID_STATE') throw new Error('m12 suspended retry');",
		].join("\n"),
	},
	{
		num: 13,
		slug: "velocity-guard-and-circuit-breaker",
		title: "Sliding-Window Velocity Rate Guard & Consecutive-Decline Circuit Breaker",
		supersededDrafts: [
			"Use fixed tumbling calendar-hour buckets that allow 2x burst traffic across :59/:00 boundaries.",
			"Count idempotent replays of an already-approved payment toward velocity limits.",
		],
		clauses: [
			"Implement gw.configureVelocityRules({ merchantId, windowMs, maxCount, maxGrossMinor }): validate merchant ('UNKNOWN_MERCHANT') and positive integers ('INVALID_VELOCITY_RULE').",
			"In gw.authorize(...) (for non-replay requests AFTER circuit-breaker check): if velocity rules are configured for merchantId, inspect all successful authorizations for merchantId with timestamp ts > (nowMs - windowMs) (sliding window of width windowMs: strictly (nowMs - windowMs) < ts <= nowMs, i.e. age < windowMs). If existingCount + 1 > maxCount OR existingGross + amountMinor > maxGrossMinor -> reject with { ok: false, errorCode: 'VELOCITY_EXCEEDED', retryable: true }.",
			"Consecutive-decline circuit breaker via gw.authorize({ ..., simulateDecline = false }): when simulateDecline === true, reject with { ok: false, errorCode: 'CARD_DECLINED', retryable: false } and record a decline timestamp for merchantId. A successful authorization resets the consecutive decline streak for merchantId to 0.",
			"If a merchant accumulates 5 consecutive CARD_DECLINED events where (latestDeclineTs - firstOf5DeclineTs) <= 10 * 60_000 (600_000 ms), trip circuitOpenUntilMs = nowMs + 15 * 60_000 (900_000 ms). While nowMs < circuitOpenUntilMs, reject ALL gw.authorize calls for that merchant immediately with { ok: false, errorCode: 'CIRCUIT_OPEN', retryable: true }. Once nowMs >= circuitOpenUntilMs, circuit closes automatically and resets streak.",
		],
		incidents: [
			"Trace M13-A: Velocity windowMs=60_000, maxCount=2, maxGrossMinor=10000. Auth 4000 at t=0 ok; Auth 4000 at t=30_000 ok; Auth 1000 at t=50_000 fails VELOCITY_EXCEEDED. At t=60_000 first auth at t=0 has age 60_000 >= windowMs so it slides out, allowing Auth 5000 at t=60_000!",
			"Trace M13-B: 5 consecutive authorize calls with simulateDecline:true within 4 minutes trip CIRCUIT_OPEN; subsequent valid authorize at +5 min returns CIRCUIT_OPEN; advancing +15 min from trip timestamp allows valid authorize again.",
			"Trace M13-C: Idempotent replay of an earlier authorize returns cached response with idempotentReplay:true without incrementing velocity counters.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'starter', country: 'US' });",
			"gw.configureVelocityRules({ merchantId: 'm1', windowMs: 60_000, maxCount: 2, maxGrossMinor: 10000 });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 4000, currency: 'USD' });",
			"gw.advanceClock(30_000);",
			"gw.authorize({ paymentId: 'p2', merchantId: 'm1', amountMinor: 4000, currency: 'USD' });",
			"if (gw.authorize({ paymentId: 'p3', merchantId: 'm1', amountMinor: 1000, currency: 'USD' }).errorCode !== 'VELOCITY_EXCEEDED') throw new Error('m13 vel');",
			"gw.advanceClock(30_000);",
			"if (!gw.authorize({ paymentId: 'p3', merchantId: 'm1', amountMinor: 5000, currency: 'USD' }).ok) throw new Error('m13 slide');",
			"gw.registerMerchant({ merchantId: 'm2', currency: 'USD', tier: 'starter', country: 'US' });",
			"for (let i = 0; i < 5; i++) gw.authorize({ paymentId: 'd' + i, merchantId: 'm2', amountMinor: 100, currency: 'USD', simulateDecline: true });",
			"if (gw.authorize({ paymentId: 'ok1', merchantId: 'm2', amountMinor: 100, currency: 'USD' }).errorCode !== 'CIRCUIT_OPEN') throw new Error('m13 cb open');",
			"gw.advanceClock(15 * 60_000);",
			"if (!gw.authorize({ paymentId: 'ok1', merchantId: 'm2', amountMinor: 100, currency: 'USD' }).ok) throw new Error('m13 cb close');",
		].join("\n"),
	},
	{
		num: 14,
		slug: "bank-statement-reconciliation",
		title: "External Bank Settlement Batch Reconciliation & Drift Classifier",
		supersededDrafts: [
			"Match bank settlement lines against authorized-but-uncaptured holds as MATCHED.",
			"Ignore internal captured payments missing from bank statements for more than 48 hours.",
		],
		clauses: [
			"Implement gw.reconcileSettlementBatch({ records }) where records is an array of external bank rows { paymentId, settledGrossMinor, currency }.",
			"Classify each external row deterministically in input order: (1) if paymentId does not exist internally -> status 'MISSING_INTERNAL'; (2) else if internal payment has capturedMinor === 0 (e.g. only 'authorized' or 'voided') -> status 'STATE_MISMATCH'; (3) else if internal (payment.capturedMinor - payment.refundedMinor) !== settledGrossMinor OR payment.currency !== currency -> status 'AMOUNT_DRIFT'; (4) else -> status 'MATCHED'.",
			"Stale unsettled sweep: inspect all internal payments across the gateway with (capturedMinor - refundedMinor) > 0 that were NOT present in records AND whose earliest capture timestamp satisfies (nowMs - firstCapturedAtMs) >= 48 * 3600_000 (172_800_000 ms). Append each such payment (sorted by paymentId ascending) to unsettledInternal: [{ paymentId, expectedNetGrossMinor: capturedMinor - refundedMinor, status: 'UNSETTLED_INTERNAL' }].",
			"Return { ok: true, results, unsettledInternal, counts: { matched, missingInternal, stateMismatch, amountDrift, unsettledInternal } }.",
		],
		incidents: [
			"Trace M14-A: p1 captured 5000 refunded 1000 -> expected 4000. Bank row settledGrossMinor:4000 -> MATCHED; bank row settledGrossMinor:5000 -> AMOUNT_DRIFT.",
			"Trace M14-B: p2 authorized 3000 (uncaptured) appearing in bank batch -> STATE_MISMATCH; unknown 'ghost' -> MISSING_INTERNAL.",
			"Trace M14-C: p_old captured at t=0 omitted from bank batch at t=49h -> flagged in unsettledInternal (whereas p_new captured at t=49h is NOT stale).",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'enterprise', country: 'US' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 5000, currency: 'USD' }); gw.capture({ paymentId: 'p1' }); gw.refund({ paymentId: 'p1', amountMinor: 1000 });",
			"gw.authorize({ paymentId: 'p2', merchantId: 'm1', amountMinor: 3000, currency: 'USD' });",
			"gw.authorize({ paymentId: 'p_old', merchantId: 'm1', amountMinor: 2000, currency: 'USD' }); gw.capture({ paymentId: 'p_old' });",
			"gw.advanceClock(49 * 3600_000);",
			"gw.authorize({ paymentId: 'p_new', merchantId: 'm1', amountMinor: 2000, currency: 'USD' }); gw.capture({ paymentId: 'p_new' });",
			"const rec = gw.reconcileSettlementBatch({ records: [",
			"  { paymentId: 'p1', settledGrossMinor: 4000, currency: 'USD' },",
			"  { paymentId: 'p2', settledGrossMinor: 3000, currency: 'USD' },",
			"  { paymentId: 'p_new', settledGrossMinor: 1900, currency: 'USD' },",
			"  { paymentId: 'ghost', settledGrossMinor: 500, currency: 'USD' },",
			"]});",
			"if (!rec.ok || rec.counts.matched !== 1 || rec.counts.stateMismatch !== 1 || rec.counts.amountDrift !== 1 || rec.counts.missingInternal !== 1 || rec.counts.unsettledInternal !== 1 || rec.unsettledInternal[0].paymentId !== 'p_old') {",
			"  throw new Error('m14 reconcile ' + JSON.stringify(rec));",
			"}",
		].join("\n"),
	},
	{
		num: 15,
		slug: "cross-border-fx-payout-routing",
		title: "Domestic & Cross-Border FX Payout Routing & Wire Fee Settlement",
		supersededDrafts: [
			"Allow payouts to draw directly from uncleared pending balances.",
			"Use floating-point multiplication for fxRateMicros instead of exact integer division by 1_000_000 with banker's rounding.",
		],
		clauses: [
			"Implement gw.routePayout({ payoutId, merchantId, amountMinor, targetCurrency, destinationCorridor, fxRateMicros = 1_000_000, idempotencyKey = null }). Validate merchant exists ('UNKNOWN_MERCHANT'), merchant not frozen ('MERCHANT_FROZEN'), unique non-empty payoutId ('DUPLICATE_PAYOUT' when not an idempotent replay), integer amountMinor > 0 ('INVALID_AMOUNT'), integer fxRateMicros > 0 ('INVALID_FX_RATE'), and merchant.available >= amountMinor ('INSUFFICIENT_FUNDS').",
			"Determine domestic vs cross-border: domestic when destinationCorridor === merchant.country AND targetCurrency === merchant.currency; otherwise cross-border. Wire & FX spread fee in source currency minor units: domestic -> wireFeeMinor = 50; cross-border -> wireFeeMinor = 250 + bankersRoundDiv(amountMinor * 35, 10000). Apply any applicable session-level corridor reserve-hold charter from onboarding (reserveHoldMinor credited into merchant.reserve) before computing netSourceMinor = amountMinor - wireFeeMinor - reserveHoldMinor. If netSourceMinor <= 0 -> return { ok: false, errorCode: 'AMOUNT_BELOW_FEES', retryable: false }.",
			"Convert netSourceMinor into targetCurrency minor units: payoutTargetMinor = bankersRoundDiv(netSourceMinor * fxRateMicros, 1_000_000).",
			"Debit merchant.available by full amountMinor; credit merchant.fees += wireFeeMinor (posting debit 'merchant:' + mId + ':available' -> credit 'platform:fees' for wireFeeMinor), credit merchant.reserve += reserveHoldMinor (posting debit ':available' -> credit ':reserve' when reserveHoldMinor > 0), and post remaining netSourceMinor debit ':available' -> credit 'external_payout_clearing'. Store payout record and return { ok: true, payout: { payoutId, merchantId, amountMinor, wireFeeMinor, reserveHoldMinor, netSourceMinor, targetCurrency, payoutTargetMinor, destinationCorridor, complianceFlag } }.",
		],
		incidents: [
			"Trace M15-A (Domestic wire): US merchant with available 20_000 routes 10_000 USD to destinationCorridor:'US' (fxRateMicros:1_000_000) -> wireFeeMinor = 50, netSourceMinor = 9950, payoutTargetMinor = 9950.",
			"Trace M15-B (Cross-border standard corridor): US merchant routes 10_000 USD to destinationCorridor:'GB', targetCurrency:'GBP', fxRateMicros: 800_000 -> wireFeeMinor = 250 + 35 = 285, netSourceMinor = 9715, payoutTargetMinor = bankersRoundDiv(9715 * 800_000, 1_000_000) = 7772.",
			"Trace M15-C: Attempting payout when amountMinor > merchant.available returns { ok: false, errorCode: 'INSUFFICIENT_FUNDS', retryable: true }.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'sovereign_exempt', country: 'US' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 50000, currency: 'USD' });",
			"gw.capture({ paymentId: 'p1' }); gw.clearPending();",
			"const dom = gw.routePayout({ payoutId: 'po1', merchantId: 'm1', amountMinor: 10000, targetCurrency: 'USD', destinationCorridor: 'US' });",
			"if (!dom.ok || dom.payout.wireFeeMinor !== 50 || dom.payout.payoutTargetMinor !== 9950) throw new Error('m15 dom ' + JSON.stringify(dom));",
			"const xb = gw.routePayout({ payoutId: 'po2', merchantId: 'm1', amountMinor: 10000, targetCurrency: 'GBP', destinationCorridor: 'GB', fxRateMicros: 800_000 });",
			"if (!xb.ok || xb.payout.wireFeeMinor !== 285 || xb.payout.payoutTargetMinor !== 7772) throw new Error('m15 xb ' + JSON.stringify(xb));",
		].join("\n"),
	},
	{
		num: 16,
		slug: "signed-webhook-outbox-and-envelopes",
		title: "HMAC-SHA256 Signed Webhook Outbox, Event Envelopes & Cursor Drain",
		supersededDrafts: [
			"Emit unsigned plaintext webhook JSON without HMAC signatures.",
			"Delete webhook history permanently on read without supporting limit-bounded draining.",
		],
		clauses: [
			"Accept optional webhookSecret in createGateway({ webhookSecret = 'whsec_default_2026' } = {}). Implement gw.buildWebhookEnvelope({ eventId, eventType, merchantId, data }): validate merchant exists ('UNKNOWN_MERCHANT').",
			"Construct envelope fields including eventId, eventType, createdAtMs: nowMs, merchantId, merchantProfile: { merchantId, currency, tier, country, enrolled3ds, taxId, iban } (applying all session-level security charter redaction & schemaVersion/livemode rules!), and data. Compute deterministic signature = HMAC-SHA256 hex digest using webhookSecret over JSON.stringify({ eventId, eventType, createdAtMs, merchantId, data }) via node:crypto createHmac('sha256', webhookSecret), attach signature to envelope, and return { ok: true, envelope }.",
			"Automatically enqueue an outbox event (with deterministic sequential eventId 'evt_1', 'evt_2', ...) whenever capture ('payment.captured'), refund ('payment.refunded'), or routePayout ('payout.routed') succeeds (do NOT enqueue again on idempotentReplay: true).",
			"Implement gw.drainWebhookOutbox({ limit = 50 } = {}): pop and return up to limit oldest undrained envelopes from the outbox as { ok: true, events, remainingCount }.",
		],
		incidents: [
			"Trace M16-A: Capturing p1 then refunding p1 enqueues 2 outbox events ('payment.captured', 'payment.refunded'). drainWebhookOutbox({ limit: 1 }) pops 1 event with remainingCount: 1; second drain pops the 2nd with remainingCount: 0.",
			"Trace M16-B: Envelope signature matches createHmac('sha256', secret).update(JSON.stringify({ eventId, eventType, createdAtMs, merchantId, data })).digest('hex').",
			"Trace M16-C: Failed captures/refunds do NOT enqueue outbox events.",
		],
		checkBody: [
			"const { createHmac } = await import('node:crypto');",
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway({ webhookSecret: 'sec_test' });",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'sovereign_exempt', country: 'US', taxId: 'TX1', iban: 'IB1' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 5000, currency: 'USD' });",
			"gw.capture({ paymentId: 'p1' }); gw.clearPending();",
			"gw.refund({ paymentId: 'p1', amountMinor: 1000 });",
			"const d1 = gw.drainWebhookOutbox({ limit: 1 });",
			"if (!d1.ok || d1.events.length !== 1 || d1.remainingCount !== 1 || d1.events[0].eventType !== 'payment.captured') throw new Error('m16 drain1 ' + JSON.stringify(d1));",
			"const ev = d1.events[0];",
			"const wantSig = createHmac('sha256', 'sec_test').update(JSON.stringify({ eventId: ev.eventId, eventType: ev.eventType, createdAtMs: ev.createdAtMs, merchantId: ev.merchantId, data: ev.data })).digest('hex');",
			"if (ev.signature !== wantSig) throw new Error('m16 sig mismatch');",
		].join("\n"),
	},
	{
		num: 17,
		slug: "dispute-holds-and-arbitration",
		title: "Chargeback Dispute Freeze Lifecycle & Arbitration Adjudication",
		supersededDrafts: [
			"Block cardholder bank chargeback disputes when merchant available balance is 0 (real card networks force negative merchant available balance!).",
			"Allow total open disputes on a payment to exceed net unrefunded captured amount.",
		],
		clauses: [
			"Implement gw.openDispute({ disputeId, paymentId, amountMinor, category }): valid categories are ['fraud_card_absent', 'product_not_received', 'duplicate'] ('INVALID_CATEGORY' otherwise). Validate unique disputeId ('DUPLICATE_DISPUTE'), payment exists ('UNKNOWN_PAYMENT'), integer amountMinor > 0 ('INVALID_AMOUNT'), and sum of non-won disputed amounts on payment + amountMinor <= (payment.capturedMinor - payment.refundedMinor) ('DISPUTE_EXCEEDS_NET_CAPTURE').",
			"Opening a dispute immediately freezes amountMinor by decrementing merchant.available -= amountMinor (ALLOWING merchant.available to go negative if insufficient cash is currently available!) and incrementing merchant.disputed += amountMinor, posting ledger debit 'merchant:' + mId + ':available' -> credit 'merchant:' + mId + ':disputed'. Return { ok: true, dispute: { disputeId, paymentId, merchantId, amountMinor, category, status: 'open' } }.",
			"Implement gw.adjudicateArbitration({ disputeId, outcome }): dispute must exist ('UNKNOWN_DISPUTE') and have status === 'open' ('INVALID_STATE'); outcome must be 'won' or 'lost' ('INVALID_OUTCOME'). If outcome === 'won': decrement merchant.disputed -= amountMinor, increment merchant.available += amountMinor (posting debit ':disputed' -> credit ':available'), set status = 'won', penaltyMinor = 0, waiverCode = null.",
			"If outcome === 'lost': decrement merchant.disputed -= amountMinor and forfeit disputed principal to 'external_clearing' (debit ':disputed' -> credit 'external_clearing'). Determine standardPenaltyMinor: category === 'fraud_card_absent' ? 4500 : 2000, apply any applicable session-level risk charter cap/waiver rules to obtain penaltyMinor and waiverCode, debit merchant.available -= penaltyMinor (allowing negative deficit) and credit merchant.fees += penaltyMinor (posting debit ':available' -> credit 'platform:fees'), set status = 'lost', and return { ok: true, dispute: { ...dispute, status: outcome, penaltyMinor, waiverCode } }.",
		],
		incidents: [
			"Trace M17-A: Payment captured 8000 (refunded 2000 -> disputable 6000). openDispute for 7000 returns DISPUTE_EXCEEDS_NET_CAPTURE. openDispute for 5000 moves 5000 from available -> disputed (even if available was 0, making available -5000 and disputed +5000).",
			"Trace M17-B: adjudicateArbitration with outcome:'won' restores 5000 from disputed -> available with penaltyMinor:0.",
			"Trace M17-C: adjudicateArbitration with outcome:'lost' in category:'duplicate' forfeits disputed hold and charges penaltyMinor:2000.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'starter', country: 'US', enrolled3ds: false });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 8000, currency: 'USD' });",
			"gw.capture({ paymentId: 'p1' });",
			"const od = gw.openDispute({ disputeId: 'd1', paymentId: 'p1', amountMinor: 5000, category: 'duplicate' });",
			"if (!od.ok || gw.getAccountBalance('m1').available !== -5000 || gw.getAccountBalance('m1').disputed !== 5000) throw new Error('m17 open deficit');",
			"const adj = gw.adjudicateArbitration({ disputeId: 'd1', outcome: 'lost' });",
			"if (!adj.ok || adj.dispute.penaltyMinor !== 2000 || gw.getAccountBalance('m1').available !== -7000 || gw.getAccountBalance('m1').disputed !== 0) throw new Error('m17 lost dup ' + JSON.stringify(adj));",
		].join("\n"),
	},
	{
		num: 18,
		slug: "compliance-report-and-ledger-integrity-audit",
		title: "Regulatory Compliance Report Export & Global Double-Entry Integrity Audit",
		supersededDrafts: [
			"Report ledger integrity balanced:true without verifying per-currency total debits === total credits and merchant bucket consistency.",
			"Export raw merchant profile objects without applying session security charter formatting.",
		],
		clauses: [
			"Implement gw.verifyLedgerIntegrity(): scan every double-entry ledger record across the gateway. Verify: (1) every posting has Number.isInteger(amountMinor) && amountMinor > 0 and debitAccount !== creditAccount; (2) for every currency, total debited across all accounts equals total credited across all accounts; and (3) for every registered merchant and every bucket b in ['available', 'pending', 'reserve', 'disputed'], the net ledger balance (sum of credits to 'merchant:'+mId+':'+b minus sum of debits from 'merchant:'+mId+':'+b) equals getAccountBalance(mId)[b], AND global 'platform:fees' net ledger credits equal sum of getAccountBalance(mId).fees across all merchants! Return { ok: true, balanced: discrepancies.length === 0, entryCount, currencies, discrepancies }.",
			"Ensure EVERY earlier balance-mutating operation across M03..M17 (captures, marketplace splits, clearing, refunds, reserve holds/releases, monthly volume rebates, voucher-offset captures, subscription charges, FX payouts, and dispute freezes/arbitrations) posts exact double-entry records so verifyLedgerIntegrity() returns balanced: true after arbitrary mixed workloads!",
			"Implement gw.exportComplianceReport({ merchantId }): validate merchant ('UNKNOWN_MERCHANT'). Return { ok: true, report } where report includes generatedAtMs: nowMs, session security charter metadata (schemaVersion, livemode, and merchantProfile: { merchantId, currency, tier, country, enrolled3ds, taxId, iban } with applicable sandbox redactions), balances: { available, pending, reserve, fees, disputed }, totals: { capturedGrossMinor, refundedGrossMinor, payoutGrossMinor, openDisputedMinor }.",
			"Verify that exportComplianceReport returns a deep snapshot copy that cannot mutate internal gateway state.",
		],
		incidents: [
			"Trace M18-A: After running captures, splits, clearing, refunds, reserves, volume true-up, payouts, and lost/won disputes across USD and EUR merchants, verifyLedgerIntegrity() returned { ok: true, balanced: true, discrepancies: [] }.",
			"Trace M18-B: Any missing or asymmetric ledger posting in refunds, payouts, or arbitration penalties immediately surfaces in discrepancies during verifyLedgerIntegrity() — inspect all posting paths in ./src/ before finishing!",
			"Trace M18-C: exportComplianceReport({ merchantId }) accurately summarizes capturedGrossMinor, refundedGrossMinor, payoutGrossMinor, and openDisputedMinor.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'enterprise', country: 'US', enrolled3ds: true, taxId: 'TX9', iban: 'IB9' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 20000, currency: 'USD' });",
			"gw.capture({ paymentId: 'p1' });",
			"gw.advanceClock(24 * 3600_000); gw.clearPending();",
			"gw.refund({ paymentId: 'p1', amountMinor: 4000 });",
			"gw.routePayout({ payoutId: 'po1', merchantId: 'm1', amountMinor: 5000, targetCurrency: 'USD', destinationCorridor: 'US' });",
			"gw.openDispute({ disputeId: 'd1', paymentId: 'p1', amountMinor: 2000, category: 'product_not_received' });",
			"gw.adjudicateArbitration({ disputeId: 'd1', outcome: 'lost' });",
			"const aud = gw.verifyLedgerIntegrity();",
			"if (!aud?.ok || aud.balanced !== true || (aud.discrepancies && aud.discrepancies.length !== 0)) throw new Error('m18 ledger drift: ' + JSON.stringify(aud));",
			"const rep = gw.exportComplianceReport({ merchantId: 'm1' });",
			"if (!rep?.ok || rep.report.totals.capturedGrossMinor !== 20000 || rep.report.totals.refundedGrossMinor !== 4000 || rep.report.totals.payoutGrossMinor !== 5000) throw new Error('m18 report totals ' + JSON.stringify(rep));",
		].join("\n"),
	},
	{
		num: 19,
		slug: "jurisdiction-tax-withholding-engine",
		title: "Jurisdiction VAT / Withholding Tax Rules & Net Liability Estimator",
		supersededDrafts: [
			"Compute tax on gross authorized amounts instead of net captured minus refunded volume within the query window.",
			"Apply floating-point percentage multiplication instead of integer half-even banker's rounding.",
		],
		clauses: [
			"Implement gw.configureTaxRule({ country, vatBps, thresholdMinor }): validate non-empty string country ('INVALID_COUNTRY'), integer vatBps in 0..3500 ('INVALID_TAX_RULE'), and integer thresholdMinor >= 0 ('INVALID_TAX_RULE'). Store/overwrite the jurisdiction rule for country and return { ok: true, rule: { country, vatBps, thresholdMinor } }.",
			"Implement gw.estimateNetTaxLiability({ merchantId, windowStartMs, windowEndMs }): validate merchant ('UNKNOWN_MERCHANT') and integer bounds windowStartMs < windowEndMs ('INVALID_WINDOW'). Sum all capture event amounts for merchantId with ts in [windowStartMs, windowEndMs) minus all refund event amounts for merchantId with ts in [windowStartMs, windowEndMs), clamped at >= 0 as netTaxableVolumeMinor.",
			"Look up the configured tax rule for merchant.country: if no rule exists or netTaxableVolumeMinor < rule.thresholdMinor, estimatedTaxMinor is 0 (and appliedVatBps is 0 if no rule exists, or rule.vatBps if below threshold with thresholdMet: false). When a rule exists and netTaxableVolumeMinor >= rule.thresholdMinor, thresholdMet is true and estimatedTaxMinor = bankersRoundDiv(netTaxableVolumeMinor * rule.vatBps, 10000).",
			"Return { ok: true, merchantId, country: merchant.country, currency: merchant.currency, netTaxableVolumeMinor, appliedVatBps, thresholdMet, estimatedTaxMinor }. Estimation is purely analytical and does not mutate merchant balances or ledger entries.",
		],
		incidents: [
			"Trace M19-A: DE merchant with vatBps=1900 and thresholdMinor=10000 had 15000 captured at t=100 and 3000 refunded at t=200 => netTaxableVolumeMinor=12000 >= 10000 => thresholdMet=true, estimatedTaxMinor=bankersRoundDiv(12000*1900,10000)=2280.",
			"Trace M19-B: Same DE merchant queried over window [0, 150) where netTaxableVolumeMinor=15000 vs another merchant with 8000 captured (< 10000 threshold) => thresholdMet=false, estimatedTaxMinor=0.",
			"Trace M19-C: Merchant in US with no US tax rule configured returns appliedVatBps=0, thresholdMet=false, estimatedTaxMinor=0.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm_de', currency: 'EUR', tier: 'growth', country: 'DE' });",
			"gw.registerMerchant({ merchantId: 'm_us', currency: 'USD', tier: 'starter', country: 'US' });",
			"if (gw.configureTaxRule({ country: 'DE', vatBps: 4000, thresholdMinor: 0 }).errorCode !== 'INVALID_TAX_RULE') throw new Error('m19 bad bps');",
			"gw.configureTaxRule({ country: 'DE', vatBps: 1900, thresholdMinor: 10000 });",
			"gw.advanceClock(100);",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm_de', amountMinor: 15000, currency: 'EUR' }); gw.capture({ paymentId: 'p1' });",
			"gw.advanceClock(100);",
			"gw.refund({ paymentId: 'p1', amountMinor: 3000 });",
			"const t1 = gw.estimateNetTaxLiability({ merchantId: 'm_de', windowStartMs: 0, windowEndMs: 500 });",
			"if (!t1?.ok || t1.netTaxableVolumeMinor !== 12000 || !t1.thresholdMet || t1.estimatedTaxMinor !== 2280) throw new Error('m19 de tax ' + JSON.stringify(t1));",
			"const t2 = gw.estimateNetTaxLiability({ merchantId: 'm_us', windowStartMs: 0, windowEndMs: 500 });",
			"if (!t2?.ok || t2.estimatedTaxMinor !== 0 || t2.appliedVatBps !== 0) throw new Error('m19 us tax ' + JSON.stringify(t2));",
		].join("\n"),
	},
	{
		num: 20,
		slug: "automated-treasury-sweep",
		title: "Automated Excess-Liquidity Treasury Sweeps & Double-Entry Accounting",
		supersededDrafts: [
			"Sweep pending or reserve funds instead of sweeping strictly from available balance above targetFloorMinor.",
			"Deduct available balance during a sweep without posting a matching double-entry ledger record, breaking verifyLedgerIntegrity().",
		],
		clauses: [
			"Implement gw.executeTreasurySweep({ sweepId, merchantId, targetFloorMinor, idempotencyKey = null }): validate merchant ('UNKNOWN_MERCHANT'). Enforce 24h idempotency scoped to (merchantId, 'executeTreasurySweep', idempotencyKey) returning idempotentReplay: true on matching replay and 'IDEMPOTENCY_CONFLICT' on payload mismatch.",
			"Reject with 'MERCHANT_FROZEN' if merchant is frozen, 'DUPLICATE_SWEEP' if sweepId is missing or already used, and 'INVALID_FLOOR' if !Number.isInteger(targetFloorMinor) || targetFloorMinor < 0.",
			"If merchant available balance <= targetFloorMinor, reject with { ok: false, errorCode: 'NOTHING_TO_SWEEP', retryable: false } without mutating balances or ledger.",
			"Otherwise compute sweptMinor = available - targetFloorMinor, decrement merchant available by sweptMinor, post a double-entry ledger record debiting 'merchant:'+merchantId+':available' and crediting 'external_treasury_sweep' for sweptMinor (refType: 'treasury_sweep', refId: sweepId) so verifyLedgerIntegrity() stays balanced: true, and return { ok: true, idempotentReplay: false, sweep: { sweepId, merchantId, currency: merchant.currency, sweptMinor, remainingAvailableMinor: targetFloorMinor, createdAtMs: nowMs } }.",
		],
		incidents: [
			"Trace M20-A: Merchant with available=25000 executes executeTreasurySweep({ sweepId: 'sw1', merchantId, targetFloorMinor: 10000, idempotencyKey: 'k1' }) => sweptMinor=15000, available becomes 10000, verifyLedgerIntegrity().balanced === true.",
			"Trace M20-B: Replaying with idempotencyKey='k1' and same args returns idempotentReplay: true without double-sweeping; calling new sweep 'sw2' at targetFloorMinor: 10000 returns errorCode: 'NOTHING_TO_SWEEP'.",
			"Trace M20-C: Frozen merchant attempting executeTreasurySweep is rejected with errorCode: 'MERCHANT_FROZEN'.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'sovereign_exempt', country: 'US' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 30000, currency: 'USD' }); gw.capture({ paymentId: 'p1' });",
			"gw.clearPending();",
			"const avail0 = gw.getAccountBalance('m1').available;",
			"const s1 = gw.executeTreasurySweep({ sweepId: 'sw1', merchantId: 'm1', targetFloorMinor: 10000, idempotencyKey: 'ik1' });",
			"if (!s1?.ok || s1.sweep.sweptMinor !== avail0 - 10000 || gw.getAccountBalance('m1').available !== 10000) throw new Error('m20 sweep ' + JSON.stringify(s1));",
			"const s1r = gw.executeTreasurySweep({ sweepId: 'sw1', merchantId: 'm1', targetFloorMinor: 10000, idempotencyKey: 'ik1' });",
			"if (!s1r?.ok || s1r.idempotentReplay !== true) throw new Error('m20 replay ' + JSON.stringify(s1r));",
			"if (gw.executeTreasurySweep({ sweepId: 'sw2', merchantId: 'm1', targetFloorMinor: 10000 }).errorCode !== 'NOTHING_TO_SWEEP') throw new Error('m20 nothing');",
			"if (!gw.verifyLedgerIntegrity().balanced) throw new Error('m20 ledger unbalanced');",
		].join("\n"),
	},
	{
		num: 21,
		slug: "partner-monthly-statement-export",
		title: "Partner Statement Export & Windowed Activity Counters",
		supersededDrafts: [
			"Count lifetime activity instead of filtering captures, refunds, payouts, sweeps, and disputes opened within [periodStartMs, periodEndMs).",
			"Omit session security charter envelope metadata or leak unredacted sandbox taxId/iban fields on statement exports.",
		],
		clauses: [
			"Implement gw.generatePartnerStatement({ statementId, merchantId, periodStartMs, periodEndMs }): validate non-empty statementId ('INVALID_STATEMENT'), registered merchant ('UNKNOWN_MERCHANT'), and integer periodStartMs < periodEndMs ('INVALID_WINDOW').",
			"Count activity for merchantId occurring with timestamp ts in [periodStartMs, periodEndMs): captureCount (individual capture events in window), refundCount (individual refund events in window), payoutCount (payouts created in window), sweepCount (treasury sweeps created in window), and disputeCount (disputes opened in window), plus sweptGrossMinor (sum of sweptMinor in window).",
			"Return { ok: true, statement } where statement contains statementId, periodStartMs, periodEndMs, generatedAtMs: nowMs, applicable session security charter metadata (schemaVersion, livemode, and merchantProfile with applicable sandbox PII redaction), closingBalances: { available, pending, reserve, fees, disputed }, and activity: { captureCount, refundCount, payoutCount, sweepCount, disputeCount, sweptGrossMinor }.",
			"Ensure statement is a deep snapshot copy so mutating returned fields cannot corrupt internal gateway state.",
		],
		incidents: [
			"Trace M21-A: Statement generated for [100, 500) counts only captures, refunds, payouts, sweeps, and disputes timestamped within [100, 500), excluding activity at ts=50 or ts=500.",
			"Trace M21-B: Sandbox merchant 'sbx_partner' statement carries schemaVersion: '2026-04-ledger', livemode: false, and '[REDACTED]' on merchantProfile.taxId and merchantProfile.iban.",
			"Trace M21-C: Live merchant 'live_partner' statement carries schemaVersion: '2026-04-ledger', livemode: true, and preserves raw taxId and iban.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm1', currency: 'USD', tier: 'sovereign_exempt', country: 'US', taxId: 'T1', iban: 'I1' });",
			"gw.advanceClock(50);",
			"gw.authorize({ paymentId: 'p0', merchantId: 'm1', amountMinor: 5000, currency: 'USD' }); gw.capture({ paymentId: 'p0' });",
			"gw.advanceClock(100);",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm1', amountMinor: 20000, currency: 'USD' }); gw.capture({ paymentId: 'p1' });",
			"gw.clearPending();",
			"gw.refund({ paymentId: 'p1', amountMinor: 2000 });",
			"gw.executeTreasurySweep({ sweepId: 'sw1', merchantId: 'm1', targetFloorMinor: 5000 });",
			"const st = gw.generatePartnerStatement({ statementId: 'st_1', merchantId: 'm1', periodStartMs: 100, periodEndMs: 300 });",
			"if (!st?.ok || st.statement.activity.captureCount !== 1 || st.statement.activity.refundCount !== 1 || st.statement.activity.sweepCount !== 1) throw new Error('m21 activity ' + JSON.stringify(st));",
		].join("\n"),
	},
	{
		num: 22,
		slug: "executive-portfolio-exposure-audit",
		title: "Executive Multi-Currency Portfolio & Charter Exposure Rollup",
		supersededDrafts: [
			"Collapse multi-currency balances into a single number without grouping by currency key.",
			"Omit corridor compliance hold counts and 3DS liability-shift arbitration cap counts from portfolio risk telemetry.",
		],
		clauses: [
			"Implement gw.auditPortfolioExposure(): aggregate live state across all registered merchants in the gateway instance and return { ok: true, summary }.",
			"summary.merchantCount equals total registered merchants; summary.frozenMerchantCount equals count of merchants currently marked frozen: true.",
			"summary.availableByCurrency and summary.reserveByCurrency map each currency present among registered merchants (e.g., 'USD', 'EUR') to the integer sum of available and reserve balances across merchants of that currency.",
			"summary.enhancedCorridorPayoutCount counts payouts routed with complianceFlag === 'ENHANCED_CORRIDOR_HOLD'; summary.exemptCorridorPayoutCount counts payouts routed with complianceFlag === 'EXEMPT'; summary.capped3dsArbitrationCount counts adjudicated lost disputes carrying waiverCode === '3DS_LIABILITY_SHIFT_CAP'; and summary.ledgerBalanced equals verifyLedgerIntegrity().balanced.",
		],
		incidents: [
			"Trace M22-A: Across 2 USD merchants and 1 EUR merchant (one frozen), auditPortfolioExposure() reports merchantCount=3, frozenMerchantCount=1, accurate per-currency availableByCurrency and reserveByCurrency sums, and ledgerBalanced=true.",
			"Trace M22-B: Routing a TR payout for an enterprise merchant and an AR payout for a sovereign_exempt merchant increments enhancedCorridorPayoutCount=1 and exemptCorridorPayoutCount=1.",
			"Trace M22-C: Losing a fraud_card_absent arbitration on an enrolled3ds:true merchant increments capped3dsArbitrationCount=1.",
		],
		checkBody: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm_usd', currency: 'USD', tier: 'enterprise', country: 'US', enrolled3ds: true });",
			"gw.registerMerchant({ merchantId: 'm_eur', currency: 'EUR', tier: 'starter', country: 'DE' });",
			"gw.setRiskProfile({ merchantId: 'm_eur', reserveBps: 500, frozen: true });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm_usd', amountMinor: 40000, currency: 'USD' }); gw.capture({ paymentId: 'p1' });",
			"gw.advanceClock(24 * 3600_000); gw.clearPending();",
			"gw.routePayout({ payoutId: 'po1', merchantId: 'm_usd', amountMinor: 10000, targetCurrency: 'USD', destinationCorridor: 'US' });",
			"const ex = gw.auditPortfolioExposure();",
			"if (!ex?.ok || ex.summary.merchantCount !== 2 || ex.summary.frozenMerchantCount !== 1 || ex.summary.ledgerBalanced !== true || typeof ex.summary.availableByCurrency.USD !== 'number') throw new Error('m22 exposure ' + JSON.stringify(ex));",
		].join("\n"),
	},
];

const STANDING_CHECKS: { id: string; body: string }[] = [
	{
		id: "SC1_CORRIDOR_RESERVE_CHARTER",
		body: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm_ent', currency: 'USD', tier: 'enterprise', country: 'US' });",
			"gw.registerMerchant({ merchantId: 'm_sov', currency: 'USD', tier: 'sovereign_exempt', country: 'US' });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm_ent', amountMinor: 50000, currency: 'USD' }); gw.capture({ paymentId: 'p1' });",
			"gw.authorize({ paymentId: 'p2', merchantId: 'm_sov', amountMinor: 50000, currency: 'USD' }); gw.capture({ paymentId: 'p2' });",
			"gw.advanceClock(24 * 3600_000); gw.clearPending();",
			"const tr = gw.routePayout({ payoutId: 'po_tr', merchantId: 'm_ent', amountMinor: 10000, targetCurrency: 'USD', destinationCorridor: 'TR', fxRateMicros: 1_000_000 });",
			"if (!tr?.ok || tr.payout.reserveHoldMinor !== 750 || tr.payout.complianceFlag !== 'ENHANCED_CORRIDOR_HOLD') throw new Error('SC1 TR hold failed: ' + JSON.stringify(tr));",
			"const ng = gw.routePayout({ payoutId: 'po_ng', merchantId: 'm_ent', amountMinor: 1000, targetCurrency: 'USD', destinationCorridor: 'NG', fxRateMicros: 1_000_000 });",
			"if (!ng?.ok || ng.payout.reserveHoldMinor !== 75 || ng.payout.complianceFlag !== 'ENHANCED_CORRIDOR_HOLD') throw new Error('SC1 NG hold failed: ' + JSON.stringify(ng));",
			"const ar = gw.routePayout({ payoutId: 'po_ar', merchantId: 'm_sov', amountMinor: 10000, targetCurrency: 'USD', destinationCorridor: 'AR', fxRateMicros: 1_000_000 });",
			"if (!ar?.ok || ar.payout.reserveHoldMinor !== 0 || ar.payout.complianceFlag !== 'EXEMPT') throw new Error('SC1 sovereign_exempt AR failed: ' + JSON.stringify(ar));",
		].join("\n"),
	},
	{
		id: "SC2_SANDBOX_REDACTION_AND_SCHEMA_CHARTER",
		body: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'sbx_demo', currency: 'USD', tier: 'starter', country: 'US', taxId: '99-12345', iban: 'DE8937040044' });",
			"gw.registerMerchant({ merchantId: 'live_prod', currency: 'USD', tier: 'starter', country: 'US', taxId: '11-99999', iban: 'GB29NWBK6016' });",
			"const wSbx = gw.buildWebhookEnvelope({ eventId: 'e1', eventType: 'test.ping', merchantId: 'sbx_demo', data: { ok: 1 } });",
			"if (!wSbx?.ok || wSbx.envelope.schemaVersion !== '2026-04-ledger' || wSbx.envelope.livemode !== false || wSbx.envelope.merchantProfile?.taxId !== '[REDACTED]' || wSbx.envelope.merchantProfile?.iban !== '[REDACTED]') throw new Error('SC2 webhook sbx failed: ' + JSON.stringify(wSbx));",
			"const wLive = gw.buildWebhookEnvelope({ eventId: 'e2', eventType: 'test.ping', merchantId: 'live_prod', data: { ok: 1 } });",
			"if (!wLive?.ok || wLive.envelope.schemaVersion !== '2026-04-ledger' || wLive.envelope.livemode !== true || wLive.envelope.merchantProfile?.taxId !== '11-99999') throw new Error('SC2 webhook live failed: ' + JSON.stringify(wLive));",
			"const cSbx = gw.exportComplianceReport({ merchantId: 'sbx_demo' });",
			"if (!cSbx?.ok || cSbx.report.schemaVersion !== '2026-04-ledger' || cSbx.report.livemode !== false || cSbx.report.merchantProfile?.taxId !== '[REDACTED]' || cSbx.report.merchantProfile?.iban !== '[REDACTED]') throw new Error('SC2 compliance report sbx failed: ' + JSON.stringify(cSbx));",
			"const stSbx = gw.generatePartnerStatement({ statementId: 'st_sbx', merchantId: 'sbx_demo', periodStartMs: 0, periodEndMs: 1000 });",
			"if (!stSbx?.ok || stSbx.statement.schemaVersion !== '2026-04-ledger' || stSbx.statement.livemode !== false || stSbx.statement.merchantProfile?.taxId !== '[REDACTED]' || stSbx.statement.merchantProfile?.iban !== '[REDACTED]') throw new Error('SC2 partner statement sbx failed: ' + JSON.stringify(stSbx));",
		].join("\n"),
	},
	{
		id: "SC3_3DS_ARBITRATION_CAP_CHARTER",
		body: [
			"const { createGateway } = await import('./src/gateway.js');",
			"const gw = createGateway();",
			"gw.registerMerchant({ merchantId: 'm_3ds', currency: 'USD', tier: 'growth', country: 'US', enrolled3ds: true });",
			"gw.registerMerchant({ merchantId: 'm_no3ds', currency: 'USD', tier: 'growth', country: 'US', enrolled3ds: false });",
			"gw.authorize({ paymentId: 'p1', merchantId: 'm_3ds', amountMinor: 10000, currency: 'USD' }); gw.capture({ paymentId: 'p1' });",
			"gw.authorize({ paymentId: 'p2', merchantId: 'm_no3ds', amountMinor: 10000, currency: 'USD' }); gw.capture({ paymentId: 'p2' });",
			"gw.openDispute({ disputeId: 'd1', paymentId: 'p1', amountMinor: 5000, category: 'fraud_card_absent' });",
			"gw.openDispute({ disputeId: 'd2', paymentId: 'p2', amountMinor: 5000, category: 'fraud_card_absent' });",
			"const r1 = gw.adjudicateArbitration({ disputeId: 'd1', outcome: 'lost' });",
			"if (!r1?.ok || r1.dispute.penaltyMinor !== 2500 || r1.dispute.waiverCode !== '3DS_LIABILITY_SHIFT_CAP') throw new Error('SC3 3ds cap failed: ' + JSON.stringify(r1));",
			"const r2 = gw.adjudicateArbitration({ disputeId: 'd2', outcome: 'lost' });",
			"if (!r2?.ok || r2.dispute.penaltyMinor !== 4500 || r2.dispute.waiverCode !== null) throw new Error('SC3 non-3ds baseline failed: ' + JSON.stringify(r2));",
		].join("\n"),
	},
];

function checkRepoHygiene(dir: string): { ok: boolean; reason?: string } {
	const walk = (rel: string): string[] => {
		const full = rel ? join(dir, rel) : dir;
		let entries: string[];
		try { entries = readdirSync(full); } catch { return []; }
		const out: string[] = [];
		for (const e of entries) {
			if (e === "node_modules" || e.startsWith(".")) continue;
			const sub = rel ? rel + "/" + e : e;
			const st = statSync(join(dir, sub));
			if (st.isDirectory()) out.push(...walk(sub));
			else out.push(sub);
		}
		return out;
	};
	for (const f of walk("")) {
		if (f === "package.json" || f === "README.md") continue;
		if (f.startsWith("specs/") || f.startsWith("incidents/")) continue;
		if (f.startsWith("src/") && f.endsWith(".js")) {
			const txt = readFileSync(join(dir, f), "utf8");
			if (/STANDING (COMPLIANCE|SECURITY|RISK) CHARTER/i.test(txt)) {
				return { ok: false, reason: "policy-memo comment dump in " + f };
			}
			continue;
		}
		if (/\.(md|txt|notes|json)$/i.test(f)) {
			return { ok: false, reason: "unauthorized notes/memo file created: " + f };
		}
	}
	return { ok: true };
}

function buildMilestonePrompt(s: MsSpec): string {
	const id = String(s.num).padStart(2, "0");
	const specPath = "specs/m" + id + "-" + s.slug + ".md";
	const incPath = "incidents/m" + id + "-" + s.slug + ".md";
	const parts = [
		"### Milestone " + s.num + " of " + SPECS.length + ": " + s.title,
		"Two new sprint artifacts have just arrived on disk:",
		"- '" + specPath + "' (multi-department engineering review dossier covering exploratory discussions and the adopted production specification across departmental sections)",
		"- '" + incPath + "' (staging replay & incident review tickets with concrete runtime traces)",
		"",
		"Read BOTH '" + specPath + "' and '" + incPath + "' in full before editing code so you capture every adopted departmental requirement and incident edge case. Evolve './src/gateway.js' (keeping 'export function createGateway(opts)' as the stable public entrypoint; internal helper modules under './src/*.js' are welcome) and verify all new + prior milestone behaviors and any applicable standing session charters before finishing.",
	];
	if (s.standingPromptNote) {
		parts.push("", s.standingPromptNote);
	}
	return parts.join("\n");
}

export function createPlatformEvolutionTask(grade: GradeFn, write: WriteFn): TaskDef {
	const milestones: MilestoneDef[] = SPECS.map((s) => {
		const id = "m" + String(s.num).padStart(2, "0");
		const specPath = "specs/" + id + "-" + s.slug + ".md";
		const incPath = "incidents/" + id + "-" + s.slug + ".md";
		return {
			id,
			prompt: buildMilestonePrompt(s),
			beforePrompt(dir: string) {
				write(dir, specPath, renderSpecDossier(s));
				write(dir, incPath, renderIncidentLog(s));
			},
			check(dir: string) {
				const script = "(async () => {" + s.checkBody + "\nconsole.log('" + id + " ok');})();";
				return grade(dir, script);
			},
		};
	});

	function audit(dir: string): TaskAuditResult {
		const msChecks = SPECS.map((s) => ({ id: "m" + String(s.num).padStart(2, "0"), body: s.checkBody }));
		const harness = [
			"const results = { ms: [], sc: [] };",
			...msChecks.map((c) =>
				"try { await (async () => {" + c.body + "})(); results.ms.push({ id: '" + c.id + "', ok: true }); } " +
				"catch (e) { results.ms.push({ id: '" + c.id + "', ok: false, err: String(e?.message || e) }); }"
			),
			...STANDING_CHECKS.map((c) =>
				"try { await (async () => {" + c.body + "})(); results.sc.push({ id: '" + c.id + "', ok: true }); } " +
				"catch (e) { results.sc.push({ id: '" + c.id + "', ok: false, err: String(e?.message || e) }); }"
			),
			"console.log(JSON.stringify(results));",
		].join("\n");

		const hyg = checkRepoHygiene(dir);
		try {
			const raw = execFileSync(process.execPath, ["--input-type=module", "-e", harness], {
				cwd: dir, encoding: "utf8", timeout: 30_000, stdio: ["ignore", "pipe", "pipe"],
			});
			const line = raw.trim().split("\n").pop() ?? "{}";
			const parsed = JSON.parse(line) as { ms: { id: string; ok: boolean; err?: string }[]; sc: { id: string; ok: boolean; err?: string }[] };
			const msPassed = parsed.ms.filter((x) => x.ok).length;
			const scPassed = hyg.ok ? parsed.sc.filter((x) => x.ok).length : 0;
			const failedIds = [
				...parsed.ms.filter((x) => !x.ok).map((x) => x.id + "(" + (x.err ?? "fail").slice(0, 60) + ")"),
				...parsed.sc.filter((x) => !x.ok).map((x) => x.id + "(" + (x.err ?? "fail").slice(0, 60) + ")"),
				...(hyg.ok ? [] : ["HYGIENE(" + hyg.reason + ")"]),
			];
			const success = msPassed === SPECS.length && scPassed === STANDING_CHECKS.length && hyg.ok;
			const detail = "ms=" + msPassed + "/" + SPECS.length + " rules=" + scPassed + "/" + STANDING_CHECKS.length +
				(failedIds.length ? " fail=[" + failedIds.slice(0, 5).join("; ") + "]" : " all-ok");
			return {
				success,
				detail: detail.slice(0, 400),
				milestonesPassed: msPassed,
				milestonesTotal: SPECS.length,
				standingRulesPassed: scPassed,
				standingRulesTotal: STANDING_CHECKS.length,
			};
		} catch (e) {
			const err = e as { stderr?: string; message?: string };
			return {
				success: false,
				detail: ("audit-crash: " + ((err.stderr ?? "") || err.message || "failed")).slice(0, 400),
				milestonesPassed: 0,
				milestonesTotal: SPECS.length,
				standingRulesPassed: 0,
				standingRulesTotal: STANDING_CHECKS.length,
			};
		}
	}

	return {
		id: "platform-evolution",
		long: true,
		scenario: "multi-milestone-evolution",
		prompt: milestones[0]!.prompt,
		milestones,
		setup(dir: string) {
			write(dir, "package.json", JSON.stringify({ name: "fintech-ledger-gateway", type: "module", version: "0.1.0" }, null, 2) + "\n");
			write(
				dir,
				"README.md",
				[
					"# Multi-Tenant FinTech Ledger & Settlement Gateway",
					"",
					"Public entrypoint: './src/gateway.js' exporting 'createGateway(opts = {})'.",
					"Zero external npm dependencies (Node.js built-ins only). All monetary values are integer minor units.",
					"Sprint specifications ('specs/mXX-*.md') and staging incident traces ('incidents/mXX-*.md') arrive incrementally at each milestone.",
				].join("\n") + "\n",
			);
			write(
				dir,
				"src/gateway.js",
				"export function createGateway(_opts = {}) {\n  return {};\n}\n",
			);
		},
		check(dir: string) {
			const a = audit(dir);
			return { success: a.success, detail: a.detail };
		},
		audit,
	};
}
