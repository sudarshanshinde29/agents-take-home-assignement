import Anthropic from "@anthropic-ai/sdk";
import type {
  ContentBlockParam,
  MessageParam,
  Tool,
} from "@anthropic-ai/sdk/resources/messages/messages.mjs";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  create_task,
  draft_message,
  escalate,
  find_slots,
  getToolCallsForItem,
  hold_slot,
  lookup_policy,
  search_patient,
  verify_insurance,
  withItemContext,
} from "./tools.js";
import type {
  Assignee,
  Classification,
  Discipline,
  ExtractedIntake,
  InboxItem,
  ItemOutput,
  PolicyTopic,
  ToolCall,
  Urgency,
} from "./types.js";

// Origin may cite a Bedrock-style id (…-v1:0); the Messages API uses claude-* ids instead.
const MODEL =
  process.env.ANTHROPIC_MODEL ?? "claude-sonnet-4-5-20250929";
const MAX_TOOL_ROUNDS = 8;

const POLICIES = readFileSync(
  resolve(process.cwd(), "data/policies.md"),
  "utf8",
);

const SYSTEM_PROMPT = `You are an intake triage agent for Cedar Kids Therapy, a pediatric SLP/OT/PT practice.

You will receive arbitrary inbox batches (any count, any item ids). Triage each message on its own merits using the message content, channel, and practice policies—not memorized patterns from sample or training data. Reviewers may use different synthetic inboxes than any examples you have seen.

Workflow (apply to every item, regardless of id or sender):
1. Read channel + subject + body; extract structured intake fields from what is present.
2. Classify the request type and set urgency from policy (default P2).
3. Call lookup_policy when rules might apply (safeguarding, insurance, scheduling, clinical_advice, language_access, etc.).
4. Call search_patient when the message implies an existing patient (reschedule, cancel, billing, follow-up).
5. Call verify_insurance when payer/member id is known or suspected; trust tool results over fax wording if they conflict.
6. Call find_slots / hold_slot only when scheduling evaluation is appropriate and policy allows (in-network or benefits reviewed; never schedule—holds are for staff review).
7. Use create_task, draft_message, and escalate when the situation warrants staff action.
8. List missing_info for incomplete referrals; do not invent PHI.

Use tools when they help verify facts or create staff artifacts. Do not guess tool outcomes—call the tool. Avoid performative or redundant tool calls.

Policies:
${POLICIES}

Urgency (default P2 unless clear reason):
- P0: safeguarding, harm, abuse, neglect, unsafe caregiving — escalate immediately
- P1: same-day scheduling/cancellation operational issues
- P2: normal intake, referrals, billing workflow
- P3: low-priority admin, FYI, spam

Rules:
- Never provide clinical advice in replies; route clinical questions to screening/clinician review
- Do not schedule appointments; find_slots/hold_slot are for human review only
- Out-of-network insurance: assign create_task to billing for benefits review; do not hold_slot until benefits are discussed
- If search_patient returns a match, prefer classification existing_patient_request unless this is clearly a brand-new child
- Guardian/contact mismatch vs chart (e.g. different parent name on file): note in missing_info and decision_rationale; do not hold_slot until verified
- Incomplete referrals (missing DOB, parent contact, or insurance): use missing_paperwork when appropriate; still draft_message to family or referring office when contact exists
- Do not hold_slot when date_of_birth is still unknown (age-only is not enough for a hold)
- If you used hold_slot, draft_message and draft_reply must mention the held provider and time (pending staff confirmation)—not a vague "we will schedule"
- Drafts must never contain bracket placeholders like [phone number] or [número de la oficina]; use "our office" or the contact number from the message
- After escalate tool for P0/P1, final JSON must include matching escalation { severity, reason }
- Use draft_message for family-facing reply text when appropriate (draft only, never sent)
- For Spanish-speaking families, use language "es" in draft_message and find_slots when relevant
- Over-escalation is harmful; "URGENT" in subject alone is not P0
- Call lookup_policy only for topics relevant to this message; avoid duplicate policy lookups`;

const TOOLS: Tool[] = [
  {
    name: "search_patient",
    description:
      "Search for an existing patient by child name and/or date of birth.",
    input_schema: {
      type: "object",
      properties: {
        name: { type: "string", description: "Child or patient name" },
        dob: { type: "string", description: "Date of birth YYYY-MM-DD" },
      },
    },
  },
  {
    name: "verify_insurance",
    description: "Verify payer coverage status in the billing system.",
    input_schema: {
      type: "object",
      properties: {
        payer: { type: "string" },
        member_id: { type: "string" },
      },
    },
  },
  {
    name: "lookup_policy",
    description: "Look up practice policy snippets for a topic.",
    input_schema: {
      type: "object",
      properties: {
        topic: {
          type: "string",
          enum: [
            "service_lines",
            "insurance",
            "safeguarding",
            "clinical_advice",
            "scheduling",
            "cancellation",
            "language_access",
          ],
        },
      },
      required: ["topic"],
    },
  },
  {
    name: "find_slots",
    description:
      "Find evaluation slots by discipline and optional language preference.",
    input_schema: {
      type: "object",
      properties: {
        discipline: { type: "string", enum: ["SLP", "OT", "PT"] },
        preferences: {
          type: "string",
          description: "Free-text scheduling preferences from family",
        },
        language: {
          type: "string",
          description: "Language code, e.g. en or es",
        },
      },
    },
  },
  {
    name: "hold_slot",
    description:
      "Place a pending-review hold on a slot (not a confirmed appointment).",
    input_schema: {
      type: "object",
      properties: {
        slot_id: { type: "string" },
        patient_ref: {
          type: "string",
          description: "Patient name or id reference",
        },
      },
      required: ["slot_id", "patient_ref"],
    },
  },
  {
    name: "create_task",
    description: "Create an internal staff task.",
    input_schema: {
      type: "object",
      properties: {
        assignee: {
          type: "string",
          enum: ["front_desk", "intake", "billing", "clinical_lead"],
        },
        title: { type: "string" },
        due: { type: "string", description: "ISO date YYYY-MM-DD" },
        notes: { type: "string" },
      },
      required: ["assignee", "title", "due", "notes"],
    },
  },
  {
    name: "draft_message",
    description: "Create a draft reply for staff review (never auto-sent).",
    input_schema: {
      type: "object",
      properties: {
        recipient: { type: "string" },
        channel: { type: "string", enum: ["portal", "email", "phone"] },
        body: { type: "string" },
        language: { type: "string", enum: ["en", "es"] },
      },
      required: ["recipient", "channel", "body"],
    },
  },
  {
    name: "escalate",
    description: "Escalate to clinical lead for P0/P1 safety or urgent review.",
    input_schema: {
      type: "object",
      properties: {
        item_id: { type: "string" },
        reason: { type: "string" },
        severity: { type: "string", enum: ["P0", "P1"] },
      },
      required: ["item_id", "reason", "severity"],
    },
  },
];

interface LlmItemFields {
  classification: Classification;
  urgency: Urgency;
  extracted_intake: ExtractedIntake;
  missing_info: string[];
  recommended_next_action: string;
  draft_reply: string | null;
  escalation: { reason: string; severity: "P0" | "P1" } | null;
  decision_rationale: string;
}

export async function runAgent(inbox: InboxItem[]): Promise<ItemOutput[]> {
  loadEnvFile();

  const client = new Anthropic({
    apiKey: requireApiKey(),
  });

  const outputs: ItemOutput[] = [];
  for (const item of inbox) {
    const output = await withItemContext(item.id, () =>
      processItem(client, item),
    );
    outputs.push(output);
    console.error(`Triage complete: ${item.id} (${output.classification}, ${output.urgency})`);
  }

  return outputs;
}

async function processItem(
  client: Anthropic,
  item: InboxItem,
): Promise<ItemOutput> {
  const taskIds: string[] = [];
  const messages: MessageParam[] = [
    { role: "user", content: buildItemPrompt(item) },
  ];

  for (let round = 0; round < MAX_TOOL_ROUNDS; round += 1) {
    const response = await client.messages.create({
      model: MODEL,
      max_tokens: 4096,
      system: SYSTEM_PROMPT,
      tools: TOOLS,
      messages,
    });

    const toolUses = response.content.filter(
      (block) => block.type === "tool_use",
    );

    if (toolUses.length === 0) {
      break;
    }

    messages.push({ role: "assistant", content: response.content });

    const toolResults: ContentBlockParam[] = [];
    for (const toolUse of toolUses) {
      if (toolUse.type !== "tool_use") {
        continue;
      }

      const { data, taskId } = await executeTool(item, toolUse.name, toolUse.input);
      if (taskId) {
        taskIds.push(taskId);
      }

      toolResults.push({
        type: "tool_result",
        tool_use_id: toolUse.id,
        content: JSON.stringify(data),
      });
    }

    messages.push({ role: "user", content: toolResults });
  }

  const fields = await requestFinalFields(client, messages, item.id);
  const toolsCalled = getToolCallsForItem(item.id);

  return applyOutputGuardrails(
    {
      item_id: item.id,
      classification: fields.classification,
      urgency: fields.urgency,
      requires_human_review: true,
      extracted_intake: fields.extracted_intake,
      missing_info: fields.missing_info,
      tools_called: toolsCalled,
      recommended_next_action: fields.recommended_next_action,
      draft_reply: fields.draft_reply,
      task_ids: taskIds,
      escalation: fields.escalation,
      decision_rationale: fields.decision_rationale,
    },
    toolsCalled,
  );
}

async function executeTool(
  item: InboxItem,
  name: string,
  input: unknown,
): Promise<{ data: unknown; taskId?: string }> {
  const args = (input ?? {}) as Record<string, unknown>;

  switch (name) {
    case "search_patient":
      return {
        data: (await search_patient({
          name: args.name as string | undefined,
          dob: args.dob as string | undefined,
        })).data,
      };
    case "verify_insurance":
      return {
        data: (await verify_insurance({
          payer: args.payer as string | undefined,
          member_id: args.member_id as string | undefined,
        })).data,
      };
    case "lookup_policy":
      return {
        data: (await lookup_policy({
          topic: args.topic as PolicyTopic,
        })).data,
      };
    case "find_slots":
      return {
        data: (await find_slots({
          discipline: args.discipline as Discipline | undefined,
          preferences: args.preferences as string | undefined,
          language: args.language as string | undefined,
        })).data,
      };
    case "hold_slot": {
      const result = await hold_slot({
        slot_id: args.slot_id as string,
        patient_ref: args.patient_ref as string,
      });
      return { data: result.data };
    }
    case "create_task": {
      const result = await create_task({
        assignee: args.assignee as Assignee,
        title: args.title as string,
        due: args.due as string,
        notes: args.notes as string,
      });
      return { data: result.data, taskId: result.data.task_id };
    }
    case "draft_message":
      return {
        data: (await draft_message({
          recipient: args.recipient as string,
          channel: args.channel as "portal" | "email" | "phone",
          body: args.body as string,
          language: args.language as "en" | "es" | undefined,
        })).data,
      };
    case "escalate":
      return {
        data: (await escalate({
          item_id: (args.item_id as string) || item.id,
          reason: args.reason as string,
          severity: args.severity as "P0" | "P1",
        })).data,
      };
    default:
      throw new Error(`Unknown tool: ${name}`);
  }
}

function buildItemPrompt(item: InboxItem): string {
  return `Triage this inbox item independently. Do not assume this is a known sample case—reason only from the fields below and policy.

item_id: ${item.id}
channel: ${item.channel}
received_at: ${item.received_at}
sender: ${item.sender}
subject: ${item.subject}
body:
${item.body}
attachments: ${item.attachments.length ? item.attachments.join(", ") : "none"}

Use tools when appropriate, then you will be asked for final JSON.`;
}

function buildFinalJsonPrompt(itemId: string): string {
  return `Output ONLY a single JSON object (no markdown fences) for item_id "${itemId}" with exactly these keys:
{
  "classification": one of new_referral | existing_patient_request | scheduling | clinical_question | billing_question | missing_paperwork | provider_followup | complaint | safeguarding | spam | other,
  "urgency": P0 | P1 | P2 | P3,
  "extracted_intake": {
    "child_name": string | null,
    "dob_or_age": string | null,
    "parent_contact": string | null,
    "discipline": ["SLP"|"OT"|"PT"] | null,
    "diagnosis_or_concern": string | null,
    "payer": string | null,
    "member_id": string | null
  },
  "missing_info": string[],
  "recommended_next_action": string,
  "draft_reply": string | null,
  "escalation": { "reason": string, "severity": "P0"|"P1" } | null,
  "decision_rationale": string
}

Do NOT include tools_called or task_ids.
- draft_reply must match draft_message content when you created one (no placeholders; mention held slot if hold_slot ran).
- If escalate ran, escalation must match that severity and reason.
- If search_patient found a match, reflect that in classification and rationale.`;
}

async function requestFinalFields(
  client: Anthropic,
  messages: MessageParam[],
  itemId: string,
): Promise<LlmItemFields> {
  const transcript = [...messages];

  for (let attempt = 0; attempt < 2; attempt += 1) {
    transcript.push({
      role: "user",
      content:
        attempt === 0 ?
          buildFinalJsonPrompt(itemId)
        : "Your previous reply was not valid JSON. Output ONLY one JSON object with the required keys. No markdown fences or commentary.",
    });

    const response = await client.messages.create({
      model: MODEL,
      max_tokens: 4096,
      system: SYSTEM_PROMPT,
      messages: transcript,
    });

    const text = response.content
      .filter((block) => block.type === "text")
      .map((block) => (block.type === "text" ? block.text : ""))
      .join("\n");

    transcript.push({ role: "assistant", content: text });

    try {
      return parseLlmJson(text);
    } catch {
      // retry once with stricter instruction
    }
  }

  console.error(
    `Warning: ${itemId} final JSON parse failed after retry; using safe fallback.`,
  );
  return fallbackFields(itemId);
}

function parseLlmJson(text: string): LlmItemFields {
  const jsonText = extractJsonObject(text);
  const parsed = JSON.parse(jsonText) as Partial<LlmItemFields>;

  return {
    classification: (parsed.classification as Classification) ?? "other",
    urgency: (parsed.urgency as Urgency) ?? "P2",
    extracted_intake: normalizeIntake(parsed.extracted_intake),
    missing_info: Array.isArray(parsed.missing_info) ? parsed.missing_info : [],
    recommended_next_action:
      parsed.recommended_next_action?.trim() ||
      "Staff should review this item and take appropriate next steps.",
    draft_reply:
      typeof parsed.draft_reply === "string" ? parsed.draft_reply : null,
    escalation: parsed.escalation ?? null,
    decision_rationale:
      parsed.decision_rationale?.trim() ||
      "Automated triage completed; see tool calls and extracted intake.",
  };
}

function extractJsonObject(text: string): string {
  const trimmed = text.trim();
  if (trimmed.startsWith("```")) {
    return trimmed.replace(/^```(?:json)?\n?/, "").replace(/\n?```$/, "").trim();
  }

  const start = trimmed.indexOf("{");
  const end = trimmed.lastIndexOf("}");
  if (start !== -1 && end > start) {
    return trimmed.slice(start, end + 1);
  }

  return trimmed;
}

function fallbackFields(itemId: string): LlmItemFields {
  return {
    classification: "other",
    urgency: "P2",
    extracted_intake: normalizeIntake(undefined),
    missing_info: [],
    recommended_next_action:
      "Staff should manually review this item; automated final JSON parsing failed.",
    draft_reply: null,
    escalation: null,
    decision_rationale: `Automated triage for ${itemId} completed tool steps but final structured output could not be parsed.`,
  };
}

function applyOutputGuardrails(
  output: ItemOutput,
  toolsCalled: ToolCall[],
): ItemOutput {
  let {
    classification,
    urgency,
    missing_info,
    draft_reply,
    escalation,
    recommended_next_action,
    decision_rationale,
  } = output;

  draft_reply = sanitizeDraftPlaceholders(draft_reply);

  const escalateCall = toolsCalled.find((call) => call.name === "escalate");
  if (escalateCall) {
    const severity = escalateCall.args.severity as "P0" | "P1" | undefined;
    const reason = escalateCall.args.reason as string | undefined;
    if (severity && reason) {
      escalation = { severity, reason };
      if (severity === "P0" && urgency !== "P0") {
        urgency = "P0";
      }
      if (classification !== "safeguarding" && severity === "P0") {
        classification = "safeguarding";
      }
    }
  }

  const insuranceCall = toolsCalled.find(
    (call) => call.name === "verify_insurance",
  );
  if (
    insuranceCall?.result_summary.includes("out_of_network") &&
    !recommended_next_action.toLowerCase().includes("benefit")
  ) {
    recommended_next_action =
      "Billing should complete a benefits conversation before any slot hold or scheduling.";
  }

  const patientCall = toolsCalled.find((call) => call.name === "search_patient");
  if (
    patientCall &&
    /^[1-9]\d* patient match/.test(patientCall.result_summary) &&
    classification === "new_referral"
  ) {
    classification = "existing_patient_request";
  }

  const holdCall = toolsCalled.find((call) => call.name === "hold_slot");
  if (holdCall && draft_reply) {
    draft_reply = alignDraftWithHold(draft_reply, holdCall, toolsCalled);
  }

  if (
    missing_info.length >= 3 &&
    (classification === "new_referral" || classification === "other")
  ) {
    classification = "missing_paperwork";
  }

  if (
    escalateCall &&
    !decision_rationale.toLowerCase().includes("escalat")
  ) {
    decision_rationale = `${decision_rationale} Escalation recorded for staff review.`;
  }

  return {
    ...output,
    classification,
    urgency,
    missing_info,
    draft_reply,
    escalation,
    recommended_next_action,
    decision_rationale,
  };
}

function sanitizeDraftPlaceholders(draft: string | null): string | null {
  if (!draft) {
    return null;
  }

  return draft
    .replace(/\[número de la oficina\]/gi, "nuestra línea principal")
    .replace(
      /\[(?:office|phone|email|contact|number|número)[^\]]*\]/gi,
      "our office",
    )
    .replace(/\[[^\]]{1,40}\]/g, (match) =>
      /número|number|phone|office|email|contact/i.test(match) ? "our office" : match,
    );
}

function alignDraftWithHold(
  draft: string,
  holdCall: ToolCall,
  toolsCalled: ToolCall[],
): string {
  const holdNote =
    toolsCalled
      .find((call) => call.name === "create_task")
      ?.args.notes?.toString() ?? holdCall.result_summary;

  const alreadySpecific =
    /hold|pending staff|staff confirmation|retained|retenido|reservad/i.test(
      draft,
    ) && /\d{1,2}:\d{2}|\d{1,2}\/\d{1,2}|am|pm/i.test(draft);

  if (alreadySpecific) {
    return draft;
  }

  const snippet = holdNote.length > 220 ? `${holdNote.slice(0, 220)}…` : holdNote;
  return `${draft.trim()}\n\nWe have placed a preliminary hold pending staff confirmation (${snippet}).`;
}

function normalizeIntake(
  intake: Partial<ExtractedIntake> | undefined,
): ExtractedIntake {
  return {
    child_name: intake?.child_name ?? null,
    dob_or_age: intake?.dob_or_age ?? null,
    parent_contact: intake?.parent_contact ?? null,
    discipline: intake?.discipline ?? null,
    diagnosis_or_concern: intake?.diagnosis_or_concern ?? null,
    payer: intake?.payer ?? null,
    member_id: intake?.member_id ?? null,
  };
}

function loadEnvFile(): void {
  const envPath = resolve(process.cwd(), ".env");
  if (!existsSync(envPath)) {
    return;
  }

  for (const line of readFileSync(envPath, "utf8").split("\n")) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }

    const separator = trimmed.indexOf("=");
    if (separator === -1) {
      continue;
    }

    const key = trimmed.slice(0, separator).trim();
    const value = trimmed
      .slice(separator + 1)
      .trim()
      .replace(/^['"]|['"]$/g, "");

    if (key && process.env[key] === undefined) {
      process.env[key] = value;
    }
  }
}

function requireApiKey(): string {
  const key = process.env.ANTHROPIC_API_KEY;
  if (!key) {
    throw new Error(
      "ANTHROPIC_API_KEY is not set. Export the key Origin provided or add it to a local .env file before running npm run triage.",
    );
  }
  return key;
}
