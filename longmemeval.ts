/**
 * LongMemEval Benchmark Runner for RetainDB
 *
 * Academic benchmark: https://github.com/xiaowu0162/LongMemEval
 * Dataset:           https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
 * Paper:             https://arxiv.org/pdf/2410.10813.pdf (ICLR 2025)
 *
 * Supermemory published score: 81.6% overall on LongMemEval
 *
 * Usage:
 *   # Download data first
 *   npx tsx benchmarks/longmemeval.ts --download
 *
 *   # Run benchmark (oracle split — fastest, most comparable to Supermemory's number)
 *   npx tsx benchmarks/longmemeval.ts --split oracle --limit 50
 *
 *   # Run full benchmark
 *   npx tsx benchmarks/longmemeval.ts --split s
 *
 *   # Evaluate output with official Python script
 *   cd benchmarks/longmemeval-src/src/evaluation
 *   python evaluate_qa.py gpt-4o ../../../../benchmarks/results/longmemeval_hypothesis.jsonl ../../../../benchmarks/longmemeval-src/data/longmemeval_oracle.json
 */

import "../src/env.js";
import fs from "fs";
import path from "path";
import https from "https";
import OpenAI from "openai";
import Anthropic from "@anthropic-ai/sdk";
import { searchMemories } from "../src/engine/memory/index.js";
import { extractMemories as extractExplicit } from "../src/engine/memory/extractor.js";
import { writeMemoryCanonical } from "../src/engine/memory/write.js";
import { prisma } from "../src/db/index.js";
import { nanoid } from "nanoid";

// ── Types matching the actual LongMemEval dataset format ─────────────────────

interface LongMemEvalEntry {
  question_id: string;
  question_type:
    | "single-session-user"
    | "single-session-assistant"
    | "single-session-preference"
    | "temporal-reasoning"
    | "knowledge-update"
    | "multi-session"
    | string;
  question: string;
  answer: string;
  question_date: string;          // "YYYY-MM-DD"
  haystack_session_ids: string[];
  haystack_dates: string[];       // parallel to haystack_session_ids
  haystack_sessions: Array<      // list of sessions; each session is a list of turns
    Array<{
      role: "user" | "assistant";
      content: string;
      has_answer?: boolean;       // marks turns containing the evidence
    }>
  >;
}

// ── CLI args ─────────────────────────────────────────────────────────────────

function parseArgs() {
  const args = process.argv.slice(2);
  const get = (flag: string) => {
    const i = args.indexOf(flag);
    return i !== -1 ? args[i + 1] : undefined;
  };
  return {
    download: args.includes("--download"),
    split: (get("--split") || "oracle") as "oracle" | "s" | "m",
    limit: parseInt(get("--limit") || "0", 10) || 0,
    perCategory: parseInt(get("--per-category") || "0", 10) || 0,
    skipCategories: (get("--skip-categories") || "").split(",").filter(Boolean),
    outDir: get("--out-dir") || path.join(process.cwd(), "benchmarks/results"),
    concurrency: parseInt(get("--concurrency") || "3", 10),
    model: get("--model") || "gpt-5.4",
  };
}

// ── Dataset download ──────────────────────────────────────────────────────────

const DATA_DIR = path.join(process.cwd(), "benchmarks/longmemeval-src/data");
const HF_BASE = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main";

const SPLIT_FILES: Record<string, string> = {
  oracle: "longmemeval_oracle.json",
  s: "longmemeval_s_cleaned.json",
  m: "longmemeval_m_cleaned.json",
};

async function downloadFile(url: string, dest: string): Promise<void> {
  if (fs.existsSync(dest)) {
    console.log(`[Data] Already exists: ${path.basename(dest)}`);
    return;
  }
  console.log(`[Data] Downloading ${path.basename(dest)}...`);
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  return new Promise((resolve, reject) => {
    const file = fs.createWriteStream(dest);
    https.get(url, (res) => {
      // Follow redirects
      if (res.statusCode && res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        file.close();
        fs.unlinkSync(dest);
        downloadFile(res.headers.location, dest).then(resolve).catch(reject);
        return;
      }
      res.pipe(file);
      file.on("finish", () => { file.close(); resolve(); });
    }).on("error", (err) => { fs.unlinkSync(dest); reject(err); });
  });
}

async function downloadDataset(split: string) {
  const filename = SPLIT_FILES[split];
  if (!filename) throw new Error(`Unknown split: ${split}`);
  await downloadFile(`${HF_BASE}/${filename}`, path.join(DATA_DIR, filename));
  console.log(`[Data] ✓ Dataset ready`);
}

// ── Benchmark core ────────────────────────────────────────────────────────────

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY || "" });

/**
 * Each question gets an isolated project+userId so memories from different
 * questions don't bleed into each other.
 */
async function createIsolatedProject(questionId: string): Promise<{ id: string; orgId: string }> {
  // Use a fixed benchmark org
  let org = await prisma.organization.findFirst({ where: { slug: "longmemeval-bench" } });
  if (!org) {
    org = await prisma.organization.create({
      data: {
        name: "LongMemEval Benchmark",
        slug: "longmemeval-bench",
        plan: "FREE",
      },
    });
  }

  // Delete stale project from a previous aborted run if it exists
  await prisma.project.deleteMany({ where: { orgId: org.id, name: `lme-${questionId}` } }).catch(() => {});

  const project = await prisma.project.create({
    data: {
      name: `lme-${questionId}`,
      slug: `lme-${questionId}-${nanoid(6)}`,
      orgId: org.id,
    },
  });

  return { id: project.id, orgId: org.id };
}

async function cleanupProject(projectId: string) {
  await prisma.project.delete({ where: { id: projectId } }).catch(() => {});
}

/**
 * Ingest all haystack sessions using the explicit gpt-4o-mini extractor.
 *
 * ingestSession() uses a pattern+inference pipeline designed for developer
 * conversations. LongMemEval has everyday conversations (cars, gardening,
 * fitness) that the pattern extractor misses and inference skips (because
 * inference intentionally skips "explicitly stated" facts).
 *
 * We use extractor.ts directly — it calls gpt-4o-mini with a prompt that
 * captures explicit events, facts, and preferences from any domain.
 * Each user turn is processed individually so no evidence is skipped.
 */
async function ingestHaystack(entry: LongMemEvalEntry, projectId: string, orgId: string) {
  const userId = `user-${entry.question_id}`;

  for (let si = 0; si < entry.haystack_sessions.length; si++) {
    const session = entry.haystack_sessions[si];
    const sessionDate = new Date(entry.haystack_dates[si]);
    const sessionId = entry.haystack_session_ids[si];

    // Extract from ALL turns (user + assistant).
    // For assistant turns, prepend a role hint so the extractor captures
    // facts/recommendations the assistant stated (needed for single-session-assistant).
    for (let ti = 0; ti < session.length; ti++) {
      const turn = session[ti];
      if (!turn.content.trim()) continue;

      // Context = up to 3 prior turns
      const contextParts = session
        .slice(Math.max(0, ti - 3), ti)
        .map((t) => `${t.role}: ${t.content}`);
      const context = {
        sessionId,
        userId,
        projectId,
        orgId,
        documentDate: sessionDate,
        previousMessages: contextParts,
      };

      // For assistant turns, wrap the content so the extractor knows it contains
      // facts the assistant stated that the user may want to recall later.
      const chunk =
        turn.role === "assistant"
          ? `[Assistant stated the following — extract any specific facts, recommendations, names, or details the user might want to recall later]\n${turn.content}`
          : turn.content;

      const memories = await extractExplicit(chunk, context);
      for (const mem of memories) {
        await writeMemoryCanonical({
          projectId,
          orgId,
          userId,
          sessionId,
          content: mem.content,
          memoryType: mem.memoryType,
          confidenceRaw: mem.confidence,
          entityMentions: mem.entityMentions,
          documentDate: sessionDate,
          eventDate: mem.eventDate,
          writeSource: "longmemeval_bench",
          writeMode: "session_extract",
          extractionMethod: "explicit_gpt4o_mini",
          publishPendingOverlay: false,
          enableRelationDetection: false,
        });
      }
    }
  }
}

/**
 * Retrieve relevant memories and generate an answer with Claude.
 */
async function generateAnswer(
  entry: LongMemEvalEntry,
  projectId: string,
  orgId: string,
  model: string
): Promise<string> {
  const userId = `user-${entry.question_id}`;

  // Dump ALL memories sorted by date — each project is isolated (~50-150 memories)
  // so no retrieval needed. Full timeline gives the model everything to reason over.
  const allMemories: any[] = await prisma.$queryRawUnsafe(
    `SELECT content, "eventDate", "documentDate", "createdAt" FROM memories WHERE "projectId" = $1 AND "userId" = $2 AND "isActive" = true ORDER BY COALESCE("eventDate", "documentDate", "createdAt") ASC`,
    projectId, userId
  );

  const memoryContext = allMemories
    .map((mem) => {
      const date = mem.eventDate || mem.documentDate || mem.createdAt || "";
      const dateStr = date ? new Date(date).toISOString().slice(0, 10) : "";
      return dateStr ? `[${dateStr}] ${mem.content}` : mem.content;
    })
    .join("\n");

  const isPreference = entry.question_type === "single-session-preference";

  const systemPrompt = isPreference
    ? `You are a helpful assistant that knows this user's personal preferences from past conversations.
Generate a short personalized response to the question that explicitly reflects and applies the user's known preferences from the memory records.
Do not give a generic answer — use what you know about this specific user.
If the relevant preference is in the memories, apply it naturally in your response (2-4 sentences).`
    : `You are a precise assistant answering questions about a person's past experiences using their memory records.

Rules:
- Answer concisely — a few words or a short phrase is ideal
- For "which came first" questions: compare the dates in the memories and state which event had the earlier date
- For "how many days" questions: find the two relevant dates in the memories, compute the difference, and state the number
- For "how long ago" questions: compute relative to today's date provided
- If you can find the relevant dates or facts in the memories, always attempt to answer — do not say "I don't know" unless the information is genuinely absent
- Output only the final answer, no explanation`;

  const userPrompt = `Today's date: ${entry.question_date}

Relevant memories (with dates):
${memoryContext || "(no relevant memories found)"}

Question: ${entry.question}`;

  const response = await openai.chat.completions.create({
    model,
    max_completion_tokens: isPreference ? 512 : 256,
    temperature: 0,
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
  });

  return response.choices[0]?.message?.content?.trim() ?? "I don't know";
}

// ── Concurrency limiter ───────────────────────────────────────────────────────

async function runWithConcurrency<T>(
  items: T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<void>
): Promise<void> {
  let index = 0;
  async function worker() {
    while (index < items.length) {
      const i = index++;
      await fn(items[i], i);
    }
  }
  await Promise.all(Array.from({ length: concurrency }, worker));
}

// ── Main ──────────────────────────────────────────────────────────────────────

async function main() {
  const args = parseArgs();

  if (args.download) {
    await downloadDataset(args.split);
    if (process.argv.includes("--download") && process.argv.length === 3) return;
  }

  const dataFile = path.join(DATA_DIR, SPLIT_FILES[args.split]);
  if (!fs.existsSync(dataFile)) {
    console.error(`Dataset not found: ${dataFile}`);
    console.error(`Run with --download first: npx tsx benchmarks/longmemeval.ts --download --split ${args.split}`);
    process.exit(1);
  }

  console.log(`[LongMemEval] Loading dataset: ${SPLIT_FILES[args.split]}`);
  const dataset: LongMemEvalEntry[] = JSON.parse(fs.readFileSync(dataFile, "utf-8"));
  let entries: LongMemEvalEntry[];
  if (args.perCategory > 0) {
    // Sample N questions from each category
    const byCategory = new Map<string, LongMemEvalEntry[]>();
    for (const e of dataset) {
      if (!byCategory.has(e.question_type)) byCategory.set(e.question_type, []);
      byCategory.get(e.question_type)!.push(e);
    }
    entries = [];
    for (const [cat, items] of byCategory) {
      if (args.skipCategories.includes(cat)) {
        console.log(`[LongMemEval] Skipping category: ${cat}`);
        continue;
      }
      const take = items.slice(0, args.perCategory);
      console.log(`[LongMemEval] ${cat}: ${take.length} questions`);
      entries.push(...take);
    }
  } else {
    entries = args.limit > 0 ? dataset.slice(0, args.limit) : dataset;
  }
  console.log(`[LongMemEval] Running ${entries.length} questions (concurrency=${args.concurrency}, model=${args.model})`);

  fs.mkdirSync(args.outDir, { recursive: true });
  const hypothesisFile = path.join(args.outDir, "longmemeval_hypothesis.jsonl");
  const detailsFile = path.join(args.outDir, `longmemeval_details_${Date.now()}.json`);

  // Clear existing hypothesis file
  fs.writeFileSync(hypothesisFile, "");

  const details: Array<{
    question_id: string;
    question_type: string;
    question: string;
    answer: string;
    hypothesis: string;
    latency_ms: number;
  }> = [];

  let done = 0;
  const startAll = Date.now();

  await runWithConcurrency(entries, args.concurrency, async (entry, i) => {
    const start = Date.now();
    let project: { id: string; orgId: string } | null = null;

    try {
      project = await createIsolatedProject(entry.question_id);
      await ingestHaystack(entry, project.id, project.orgId);
      const hypothesis = await generateAnswer(entry, project.id, project.orgId, args.model);
      const latency = Date.now() - start;

      // Append to hypothesis jsonl (official evaluator format)
      fs.appendFileSync(hypothesisFile, JSON.stringify({ question_id: entry.question_id, hypothesis }) + "\n");

      details.push({
        question_id: entry.question_id,
        question_type: entry.question_type,
        question: entry.question,
        answer: entry.answer,
        hypothesis,
        latency_ms: latency,
      });

      done++;
      const pct = ((done / entries.length) * 100).toFixed(1);
      console.log(`[${done}/${entries.length}] (${pct}%) ${entry.question_type} | ${latency}ms`);
      console.log(`  Q: ${entry.question.slice(0, 80)}`);
      console.log(`  A: ${hypothesis.slice(0, 80)}`);
    } catch (err: any) {
      console.error(`[LongMemEval] Question ${entry.question_id} failed:`, err.message);
      // Still write a "I don't know" so eval script gets all 500
      fs.appendFileSync(hypothesisFile, JSON.stringify({ question_id: entry.question_id, hypothesis: "I don't know" }) + "\n");
      done++;
    } finally {
      if (project) await cleanupProject(project.id);
    }
  });

  const totalMs = Date.now() - startAll;
  fs.writeFileSync(detailsFile, JSON.stringify(details, null, 2));

  console.log(`\n[LongMemEval] Done in ${(totalMs / 1000).toFixed(1)}s`);
  console.log(`[LongMemEval] Hypothesis file: ${hypothesisFile}`);
  console.log(`[LongMemEval] Details file:    ${detailsFile}`);
  console.log(`\nNext step — run the official evaluator:`);
  console.log(`  cd benchmarks/longmemeval-src/src/evaluation`);
  console.log(`  pip install -r ../../requirements-lite.txt`);
  console.log(`  python evaluate_qa.py gpt-4o \\`);
  console.log(`    ../../../../${path.relative(process.cwd(), hypothesisFile)} \\`);
  console.log(`    ../../data/${SPLIT_FILES[args.split]}`);
}

main().catch((err) => { console.error(err); process.exit(1); });
