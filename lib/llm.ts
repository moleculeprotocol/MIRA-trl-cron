import * as fs from "node:fs/promises"
import * as path from "node:path"
import { anthropic } from "@ai-sdk/anthropic"
import { generateText, Output } from "ai"
import { jsonrepair } from "jsonrepair"
import { z } from "zod"
import {
  EXTRACTION_MODEL,
  EXTRACTION_VERSION,
  REASONING_MODEL,
  TEMPERATURE,
} from "./config.js"
import type { DataRoomFile } from "./molecule.js"

const OUTPUT_BASE_DIR = path.join(process.cwd(), "output")

function getProjectOutputDir(projectId: string): string {
  return path.join(OUTPUT_BASE_DIR, projectId)
}

const QUESTIONNAIRE = `## Project Overview & Scientific Foundation
  - Project Title (Brief, descriptive name for the therapeutic program)
  - Therapeutic Concept Summary (One-paragraph overview of the approach and its novelty)
  - Target Indication (Specific disease or condition being addressed)
  - Patient Population Size (Estimated number of patients who could benefit from the therapy)
  - Mechanism of Action (Detailed explanation of how the intervention produces therapeutic effect)
  - Biological Target (Specific molecular target (protein, pathway, gene) being modulated (if considered non-confidential))
  - Development Timeline & Milestones (Next 3 major milestones (with estimated dates))

  ## Experimental Evidence & Development Stage
  This section is critical for TRL classification. Be thorough and specific.

  ### Laboratory Work Status
  - Has Experimental Work Been Conducted? (Yes/No - Answer "Yes" if ANY wet-lab experiments, assays, or empirical testing has been performed, even if preliminary or inconclusive)
  - Types of Experiments Performed (List all: binding assays, enzymatic assays, cell-based assays, animal studies, computational simulations with experimental validation, etc.)
  - Experimental Results Summary (Key quantitative findings: Kd values, IC50/EC50, % inhibition, binding affinity, selectivity ratios, p-values, etc.)

  ### Model Systems Used
  - In Vitro Systems (Cell lines used, biochemical assays, cell-free systems - specify if immortalized lines vs primary cells)
  - Advanced In Vitro Models (Patient-derived cells, organoids, 3D co-culture systems, tissue explants - specify if disease phenotypes demonstrated)
  - In Vivo Models (Animal models used: species, genetic background, disease model type - e.g., xenograft, transgenic, chemically-induced)
  - Disease Relevance of Models (Do the models recapitulate key pathophysiological features of the target human disease? Explain how)

  ### Efficacy Evidence
  - Proof-of-Concept Results (Has therapeutic effect been demonstrated? Describe outcomes: tumor size reduction, functional improvement, biomarker changes, disease progression delay)
  - Dose-Response Data (Has dose-response relationship been established? Provide data if available)
  - Reproducibility (Have key results been replicated? Number of independent experiments, statistical significance)
  - Controls and Quality (Were appropriate controls used? Describe experimental rigor)

  ### Safety & Development Readiness
  - Preliminary Safety Observations (Any toxicity signals observed in preclinical tests? Tolerability at efficacious doses?)
  - Therapeutic Window (Evidence of separation between efficacious and toxic doses?)
  - Manufacturing Considerations (GMP feasibility assessed? CMC challenges identified? Delivery route viability?)
  - Regulatory Pathway (IND-enabling studies planned or completed? Regulatory interactions?)

  ## Team Information
  - Key Personnel List (Names and roles of primary team members)
  - Affiliations (Names and location of the institution that team members work in/with)
  - Team Expertise Areas (Relevant backgrounds and capabilities of the team)

  ## Intellectual Property Status
  - Patent Application Status (Whether patents are provisional, filed, or granted)
  - Scope of IP Protection (Type of claims being pursued (composition of matter, method of use, target))
  - Freedom-to-Operate Assessment (Known blocking patents or FTO concerns)`

const TRL_INSTRUCTIONS = `## Instruction for Classification

Objective: Classify the project into TRL 1, 2, or 3 based on the presence and maturity of experimental evidence. Classification must be discrete with no intermediate assignments. If a project exhibits characteristics of multiple TRLs, assign the lower TRL to maintain conservative and rigorous evaluation standards.

Process: Follow the systematic decision tree using the stage definitions and key criteria to determine the appropriate TRL. Classification serves as a gateway decision that determines which detailed scoring rubric will be applied in subsequent evaluation. The classification system leverages machine-readable formats and standardized criteria, enabling AI models to automate classification while maintaining flexibility for human expert review in ambiguous cases.

## TRL 1: Concept Alone (Theoretical Stage)
### Stage Definition

At TRL 1, research focuses purely on conceptual or theoretical work, with no experimental evidence or practical applications. This stage is characterized by hypothesis formulation, literature synthesis, and theoretical modeling without empirical validation. Projects remain speculative, grounded in scientific reasoning and existing knowledge rather than direct experimental observation.

### Key Classification Criteria

1. Evidence of Research Activities
- No experimental research or laboratory testing has been conducted
- Documentation consists exclusively of theoretical models, literature reviews, white papers, or computational predictions
- Concept exists only in written or computational form

2. Nature of Work
- Project is entirely focused on theoretical or conceptual ideas
- No proof-of-concept experiments are present or planned in current scope
- Work involves analysis, synthesis, or modeling of existing knowledge

3. Scientific Hypothesis
- A biologically plausible hypothesis may exist but lacks any experimental validation
- Hypothesis strength is evaluated based on alignment with existing scientific knowledge and published literature
- Mechanism of action is proposed but unproven

### Boundary Considerations

TRL 1 vs. TRL 2 Distinction: If ANY experimental work has been conducted (even preliminary, inconclusive, or failed experiments), the project advances to TRL 2. The presence of empirical data, regardless of quality, indicates progression beyond pure concept.

## TRL 2: Speculative Research Conducted (Early Feasibility Stage)
### Stage Definition

At TRL 2, initial feasibility studies or speculative research are performed to test theoretical concepts. Experiments may be limited in scope, preliminary in nature, or inconclusive in results, but the presence of experimental data distinguishes this stage from purely conceptual work. Research at this level explores whether theoretical hypotheses can be validated through empirical observation, even if validation remains incomplete or uncertain.

### Key Classification Criteria
1. Evidence of Experimental Research
- Early feasibility or speculative research has been conducted (e.g., initial in vitro experiments, biochemical assays, computational simulations with experimental validation)
- Experimental design may lack robustness, use simplified systems, or have methodological limitations, but provides preliminary empirical insights
- Laboratory work has generated data, even if results are ambiguous or require further validation

2. Support for Hypothesis
- Early-stage experiments provide some support for the hypothesis but are not definitive
- Results may indicate potential mechanisms of action, initial feasibility, or preliminary target engagement
- Data suggest the concept is worth pursuing but require additional validation

3. Emerging Evidence
- Emerging experimental evidence validating the concept or mechanism of action is present, even if incomplete or preliminary
- Data demonstrate that the proposed approach is technically feasible in simplified systems
- Initial biological activity, target engagement, or phenotypic effects observed

### Boundary Considerations

TRL 2 vs. TRL 3 Distinction: If experiments have been conducted in disease-relevant in vivo models (animal disease models, patient-derived organoids) showing early efficacy, the project advances to TRL 3. The key differentiator is validation in physiologically relevant systems that model human disease, rather than simplified in vitro systems.

## TRL 3: Early-Stage Evidence for Practical Use (Foundational Research)
### Stage Definition

At TRL 3, foundational research provides evidence supporting practical application, with experiments confirming early feasibility in disease-relevant preclinical models. This stage is characterized by proof-of-concept in systems that recapitulate key aspects of human disease biology, demonstrating that the therapeutic approach shows efficacy in models predictive of clinical outcomes.

### Key Classification Criteria
1. Experimental Evidence in Disease-Relevant Models
- Experiments conducted in relevant in vivo models (e.g., rodent disease models, genetically engineered animals) or advanced in vitro models (e.g., patient-derived organoids, tissue explants, 3D co-culture systems) confirm early feasibility
- Evidence must demonstrate potential applicability to real-world therapeutic use cases
- Models recapitulate key pathophysiological features of the target human disease

2. Efficacy Demonstration
- Early-stage efficacy is shown in preclinical disease models with measurable, clinically relevant outcomes (e.g., tumor size reduction, functional improvement, biomarker modulation, disease progression delay)
- Results support the hypothesis with quantitative, reproducible outcomes
- Dose-response relationships or pharmacodynamic effects observed

3. Preliminary Safety and Scalability Considerations
- Initial indications of safety profile (e.g., absence of major toxicities in preclinical tests, tolerability at efficacious doses)
- Early consideration of development factors such as Good Manufacturing Practice (GMP) feasibility, Chemistry, Manufacturing, and Controls (CMC) requirements, or delivery route viability
- Preliminary assessment of therapeutic window and dose range

### Boundary Considerations

TRL 3 vs. TRL 4+ Distinction: Progression beyond TRL 3 typically involves IND-enabling studies, formal toxicology packages, GMP manufacturing, and regulatory pathway definition. While ERAF-AI focuses on TRL 1-3, projects demonstrating comprehensive preclinical packages may be candidates for transition to clinical development frameworks.

## Classification Decision Process
### Systematic Decision Tree

Question 1: Has ANY experimental laboratory work been conducted?
- NO: Project is TRL 1 (Concept Alone)
- YES: Proceed to Question 2

Question 2: Have experiments been conducted in disease-relevant in vivo models or advanced disease-modeling systems?
- NO: Project is TRL 2 (Speculative Research Conducted)
- YES: Proceed to Question 3

Question 3: Do results demonstrate early proof-of-concept efficacy in disease models with measurable outcomes?
- NO: Project is TRL 2 (experiments conducted but not yet validated in relevant models)
- YES: Project is TRL 3 (Early-Stage Evidence for Practical Use)

## Edge Cases and Ambiguity Resolution
### Conservative Classification Principle

When a project exhibits characteristics of multiple TRLs or falls in a gray area, assign the lower TRL. This ensures that projects are held to appropriate evidence standards before advancing to more stringent evaluation criteria.

### Common Ambiguous Scenarios

Computational Predictions with Experimental Validation: If computational models are supported by limited experimental validation, classify as TRL 2. Pure computational work without wet-lab validation remains TRL 1.

In Vitro Studies with Disease-Relevant Cells: Patient-derived cells in 2D culture generally constitute TRL 2. Patient-derived organoids or 3D tissue models with demonstrated disease phenotypes may qualify as TRL 3 if they show therapeutic effects.

Failed or Negative Experiments: Projects with completed experiments that yielded negative or inconclusive results should be classified based on the sophistication of models tested (TRL 2 for in vitro, TRL 3 for in vivo). Do not return to TRL 1; the presence of data indicates progression beyond concept stage.

Preliminary In Vivo Studies: Single pilot experiments in animal models without replication, dose-response data, or statistical rigor may remain TRL 2. Progression to TRL 3 requires reproducible efficacy with quantitative outcomes.

## Special Classifications
### Pre-TRL 1

Projects that lack a coherent scientific hypothesis or require substantial concept refinement before evaluation. These projects should be flagged for strategic redirection or additional foundational work before formal assessment.

### TRL >3

Projects demonstrating comprehensive preclinical packages beyond the scope of ERAF-AI (e.g., IND-enabling studies completed, GMP manufacturing established, formal toxicology packages). These projects should be flagged for evaluation under clinical-stage frameworks.

## Output Requirements

### Required Output Format:

TRL Classification: Pre-TRL 1, TRL 1, TRL 2, TRL 3, or TRL >3

Confidence: High, Medium, or Low

Rationale: Brief explanation (2-3 sentences) citing specific evidence from the project that supports the classification decision

Key Indicators: List the specific pieces of evidence that determined the classification
- Indicator 1
- Indicator 2
- Indicator 3

### Example Output:

TRL Classification: TRL 2 (Speculative Research Conducted)

Confidence: High

Rationale: The project has conducted initial in vitro binding assays demonstrating target engagement with measurable affinity (Kd = 50 nM). However, no experiments have been performed in disease-relevant animal models or organoid systems. The presence of preliminary experimental data advances the project beyond pure concept (TRL 1), but lack of in vivo validation keeps it at TRL 2.

Key Indicators:
- Biochemical binding data from cell-free assays (Kd = 50 nM)
- No disease-relevant in vivo or organoid studies conducted
- Experimental design uses simplified in vitro systems only`

const MILESTONE_INSTRUCTIONS = `## Dates & Milestones
Extract every date-anchored event mentioned in the document. These are used to build a project schedule and to judge whether the project is on track. Capture BOTH:
- **Past events / achievements**: completed experiments, funding rounds closed, patents filed/granted, regulatory interactions held, hires made.
- **Future / planned milestones**: upcoming study starts or readouts, IND filing targets, manufacturing runs, funding goals, commercial timelines.

For each milestone:
- **title**: a short name for the event.
- **description**: what the milestone entails.
- **date**: normalize to ISO 8601 when possible — "YYYY-MM-DD", "YYYY-MM", or "YYYY". For quarters use the form "2025-Q1". If only relative wording is given ("in 6 months", "next year"), keep the original wording verbatim.
- **date_precision**: how precisely the date is specified.
- **status**: completed, in_progress, planned, delayed, cancelled, or unknown.
- **category**: the domain of the milestone (regulatory, clinical, preclinical, research, manufacturing, cmc, funding, ip, partnership, commercial, other).
- **source_quote**: the verbatim sentence/phrase the milestone was derived from, for traceability.
- **page**: 1-indexed page number if applicable.

Only include milestones that are explicitly grounded in the document. Do NOT invent or infer dates that are not stated. If no dated events are present, return an empty milestones array.

IMPORTANT: Return **milestones** as a real JSON array of objects — never as a single string containing serialized JSON. Inside string values (especially source_quote), escape any double quotes as \\" so the output is valid JSON.

Also determine **document_date**: the date the document itself was authored, published, or last updated (from a cover page, footer, "as of" date, version date, etc.). Normalize to ISO 8601. Omit if it cannot be determined — do not guess.`

const EXTRACTION_PROMPT = `You are extracting content from a biotech/science project document to support Technology Readiness Level (TRL) assessment.

## Your Task
Extract ALL scientifically relevant content from this document. Create one content block for each distinct section, figure, table, or page that contains meaningful information.

## What Makes Content TRL-Relevant
Focus on evidence that helps classify a project as TRL 1 (concept only), TRL 2 (early experiments), or TRL 3 (disease-model validation):

**Experimental Evidence** (most critical):
- What experiments were done? (assays, studies, screens)
- What model systems? (cell lines, organoids, animal models, patient samples)
- What results? (quantitative data, efficacy measures, dose-response)
- What quality indicators? (controls, replication, statistical significance)

**Development Progress**:
- Current stage (discovery, lead optimization, preclinical, IND-enabling)
- Manufacturing/CMC status
- Regulatory pathway and interactions
- Timeline and upcoming milestones

**Project Context**:
- Therapeutic target and mechanism of action
- Indication and patient population
- Team expertise and affiliations
- IP status (patents filed, granted, FTO)
- Funding status

## Content Block Guidelines
- Create separate blocks for: each page with distinct content, each figure/diagram, each table, each major text section
- For figures: describe what the figure shows, the experiment type, and extract any quantitative values (IC50, EC50, % inhibition, p-values, etc.)
- For tables: describe columns and extract key data points
- For text: summarize claims AND the evidence supporting them
- Include page numbers (1-indexed) when the document has multiple pages

${MILESTONE_INSTRUCTIONS}

## Skip These
- Logos, stock photos, building images
- Generic marketing language without data
- Contact info, legal disclaimers
- Content that adds nothing to TRL assessment

If the entire document is irrelevant (pure branding, logos only), just provide a brief summary explaining why, set relevance to "none", and return an empty milestones array.`

type SupportedMimeType =
  | "application/pdf"
  | "image/png"
  | "image/jpeg"
  | "image/gif"
  | "image/webp"
  | "text/plain"
  | "text/markdown"

const TEXT_MIME_TYPES: ReadonlySet<SupportedMimeType> = new Set([
  "text/plain",
  "text/markdown",
])

function isTextMimeType(mimeType: SupportedMimeType): boolean {
  return TEXT_MIME_TYPES.has(mimeType)
}

const trlValueSchema = z.object({
  trl_classification: z.enum([
    "pre-trl-1",
    "trl-1",
    "trl-2",
    "trl-3",
    "trl-gt-3",
  ]),
  confidence: z.enum(["high", "medium", "low"]),
  rationale: z.string(),
  key_indicators: z.array(z.string()),
})

const contentBlockSchema = z.object({
  page: z.number().nullish().describe("Page number (1-indexed) if applicable"),
  type: z.string().describe("text, figure, table, diagram, image, or mixed"),
  title: z.string().nullish().describe("Section or figure title if present"),
  content: z.string().describe("Extracted content, description, or data"),
})

function lenientArray<T extends z.ZodTypeAny>(schema: T) {
  return z.preprocess((val) => {
    if (typeof val === "string") {
      // The model sometimes serializes a nested array as a JSON string.
      // Recover via jsonrepair-backed parsing; fall back to the raw value
      // (which then fails array validation and triggers retry/recovery).
      const parsed = tolerantJsonParse(val)
      return parsed !== undefined ? parsed : val
    }
    return val
  }, z.array(schema))
}

const milestoneSchema = z.object({
  title: z.string().describe("Short name for the milestone or event"),
  description: z.string().describe("What the milestone entails"),
  date: z
    .string()
    .describe(
      "Normalized to ISO 8601 (YYYY-MM-DD, YYYY-MM, YYYY, or YYYY-Qn) when possible, otherwise the raw wording as stated",
    ),
  date_precision: z
    .enum(["day", "month", "quarter", "year", "relative", "unknown"])
    .describe("How precisely the date is specified in the document"),
  status: z
    .enum([
      "completed",
      "in_progress",
      "planned",
      "delayed",
      "cancelled",
      "unknown",
    ])
    .describe("Current status of the milestone as stated in the document"),
  category: z
    .enum([
      "regulatory",
      "clinical",
      "preclinical",
      "research",
      "manufacturing",
      "cmc",
      "funding",
      "ip",
      "partnership",
      "commercial",
      "other",
    ])
    .describe("Domain the milestone belongs to"),
  source_quote: z
    .string()
    .nullish()
    .describe("Verbatim text the milestone was derived from, for traceability"),
  page: z.number().nullish().describe("Page number (1-indexed) if applicable"),
})

const extractedDocumentSchema = z.object({
  document_type: z
    .string()
    .describe(
      "pitch_deck, experiment_report, publication, regulatory, presentation, figure, or other",
    ),
  relevance: z
    .enum(["high", "medium", "low", "none"])
    .describe("Relevance to TRL assessment"),
  summary: z.string().describe("2-3 sentence overview of the document"),

  // Flexible content extraction - works for any document type
  content_blocks: z
    .array(contentBlockSchema)
    .describe("Extracted content sections, figures, tables, etc."),

  // Key structured findings (simple strings, AI extracts what's relevant)
  key_findings: z
    .array(z.string())
    .describe(
      "Most important findings for TRL assessment: experiments, results, IP, regulatory, team, etc.",
    ),

  document_date: z
    .string()
    .nullish()
    .describe(
      "Date the document itself was authored/published/updated (ISO 8601). Omit if not determinable.",
    ),
  milestones: lenientArray(milestoneSchema).describe(
    "Date-anchored events: past achievements and future planned milestones with their dates and status",
  ),
})

async function saveCachedExtraction(
  projectId: string,
  cacheFilename: string,
  data: ExtractedDocument,
  filePath: string,
): Promise<void> {
  await ensureOutputDir(projectId)
  const cachePath = path.join(getProjectOutputDir(projectId), cacheFilename)
  const dataWithMeta = {
    file_path: filePath,
    extraction_version: EXTRACTION_VERSION,
    ...data,
  }
  await fs.writeFile(cachePath, JSON.stringify(dataWithMeta, null, 2), "utf-8")
}

function getMimeType(
  contentType: string,
  filePath: string,
): SupportedMimeType | null {
  const supportedTypes: SupportedMimeType[] = [
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "text/plain",
    "text/markdown",
  ]

  if (supportedTypes.includes(contentType as SupportedMimeType)) {
    return contentType as SupportedMimeType
  }

  const extMap: Record<string, SupportedMimeType> = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
  }

  const ext = path.extname(filePath).toLowerCase()
  return extMap[ext] ?? null
}

async function generateCacheFilename(file: DataRoomFile): Promise<string> {
  const input = `${file.did}:${file.version}:${file.path}`
  const encoder = new TextEncoder()
  const data = encoder.encode(input)
  const hashBuffer = await crypto.subtle.digest("SHA-256", data)
  const hashArray = Array.from(new Uint8Array(hashBuffer))
  const hash = hashArray.map((b) => b.toString(16).padStart(2, "0")).join("")
  return `${hash}.json`
}

async function ensureOutputDir(projectId: string): Promise<void> {
  const projectDir = getProjectOutputDir(projectId)
  try {
    await fs.access(projectDir)
  } catch {
    await fs.mkdir(projectDir, { recursive: true })
  }
}

async function getCachedExtraction(
  projectId: string,
  cacheFilename: string,
): Promise<CachedExtraction | null> {
  try {
    const cachePath = path.join(getProjectOutputDir(projectId), cacheFilename)
    const content = await fs.readFile(cachePath, "utf-8")
    return JSON.parse(content) as CachedExtraction
  } catch {
    return null
  }
}

export async function fillOutQuestionnaire(inputText: string): Promise<string> {
  console.log("Starting AI questionnaire generation...")

  const prompt = `You are a biotech, science and pharma expert and your job is to fill out the following biotech project questionnaire based on the raw project data.
  This questionnaire will later be used to assess the Technology Readiness Levels (TRL) of the project, so keep that in mind when filling out the questionnaire.

  <questionnaire>
  ${QUESTIONNAIRE}
  </questionnaire>

  <raw-project-data>
  ${inputText}
  </raw-project-data>

  Fill out each field in the questionnaire based on the information found in the raw project data. If a field cannot be determined from the data, write "Not specified" for that field.

  Some files carry an "Uploader metadata" line (category, tags, description) set by the person who uploaded the file, often from an AI suggestion. Use it only as a hint for interpreting that file. It is not evidence: never state that an experiment, model system, result, patent or milestone exists based on the metadata alone; it must be supported by the extracted document content.

  Important:
  Format your response as markdown with a clear header for each field using ### headings`

  const { text } = await generateText({
    model: anthropic(REASONING_MODEL),
    temperature: TEMPERATURE.questionnaire,
    prompt,
  })

  console.log("Questionnaire generation complete")
  return text
}

export type TrlAnalysis = z.infer<typeof trlValueSchema>

export async function getTrlAnalysis(
  questionnaireText: string,
): Promise<TrlAnalysis> {
  console.log("Starting AI TRL classification...")

  const prompt = `${TRL_INSTRUCTIONS}

<questionnaire>
${questionnaireText}
</questionnaire>`

  const { output } = await generateText({
    model: anthropic(REASONING_MODEL),
    temperature: TEMPERATURE.classification,
    prompt,
    output: Output.object({ schema: trlValueSchema }),
  })

  console.log(`TRL classification complete: ${output.trl_classification}`)
  return output
}

export type ExtractedDocument = z.infer<typeof extractedDocumentSchema>
export type ContentBlock = z.infer<typeof contentBlockSchema>
export type Milestone = z.infer<typeof milestoneSchema>

export type CachedExtraction = ExtractedDocument & {
  file_path?: string
  extraction_version?: number
}

type DownloadResult =
  | { ok: true; data: Buffer; mimeType: SupportedMimeType }
  | { ok: false; reason: "unsupported" | "download_error" }

async function downloadFileData(file: DataRoomFile): Promise<DownloadResult> {
  const mimeType = getMimeType(file.contentType, file.path)
  if (!mimeType) {
    console.log(`Unsupported file type: ${file.path} (${file.contentType})`)
    return { ok: false, reason: "unsupported" }
  }

  // Locally-provided files (from input/files/<oclId>/) are read from disk
  // instead of fetched over the network.
  if (file.localPath) {
    try {
      const data = await fs.readFile(file.localPath)
      return { ok: true, data, mimeType }
    } catch (error) {
      console.error(`Failed to read local file ${file.localPath}:`, error)
      return { ok: false, reason: "download_error" }
    }
  }

  const response = await fetch(file.downloadUrl)
  if (!response.ok) {
    console.error(`Failed to download ${file.path}: ${response.status}`)
    return { ok: false, reason: "download_error" }
  }

  return { ok: true, data: Buffer.from(await response.arrayBuffer()), mimeType }
}

/**
 * Upper bound on characters of text-file content we inline into the prompt.
 * Text files (.txt/.md) are sent as raw tokens rather than as a native file
 * part, so a pathologically large file could blow the context window. ~500k
 * chars (~125k tokens) is generous for real dataroom text while staying safe.
 */
const MAX_TEXT_FILE_CHARS = 500_000

function buildFileMessageContent(
  fileData: Buffer,
  mimeType: SupportedMimeType,
  promptText: string,
) {
  // Text files (.txt/.md) carry no binary structure — decode and inline the
  // content as text so the same extraction schema/prompt applies as for PDFs.
  if (isTextMimeType(mimeType)) {
    let text = fileData.toString("utf-8")
    if (text.length > MAX_TEXT_FILE_CHARS) {
      console.warn(
        `Text file exceeds ${MAX_TEXT_FILE_CHARS} chars; truncating for extraction`,
      )
      text = `${text.slice(0, MAX_TEXT_FILE_CHARS)}\n\n[Content truncated]`
    }
    return [
      {
        type: "text" as const,
        text: `<document>\n${text}\n</document>`,
      },
      { type: "text" as const, text: promptText },
    ]
  }

  const filePart =
    mimeType === "application/pdf"
      ? ({
          type: "file" as const,
          data: fileData,
          mediaType: mimeType,
        } as const)
      : ({
          type: "image" as const,
          image: fileData,
          mediaType: mimeType,
        } as const)
  return [filePart, { type: "text" as const, text: promptText }]
}

/** Parses JSON, falling back to jsonrepair for lightly-malformed output. */
function tolerantJsonParse(text: string): unknown | undefined {
  try {
    return JSON.parse(text)
  } catch {}
  try {
    return JSON.parse(jsonrepair(text))
  } catch {}
  return undefined
}

/**
 * Best-effort recovery when the model returned valid-ish JSON but serialized one
 * or more array fields as a (possibly malformed) JSON string. This is only a
 * backstop — the primary defense is using the rich extraction schema, which
 * Claude does not stringify. Some malformed outputs (e.g. unescaped quotes
 * inside string values) are unrecoverable by any parser and return null.
 */
function recoverStructuredOutput<T>(
  error: unknown,
  schema: z.ZodType<T>,
  arrayKeys: string[],
): T | null {
  const err = error as
    | { text?: unknown; cause?: { value?: unknown } }
    | undefined

  let raw: unknown
  if (typeof err?.text === "string") {
    raw = tolerantJsonParse(err.text)
    if (raw === undefined) return null
  } else if (err?.cause?.value && typeof err.cause.value === "object") {
    raw = err.cause.value
  } else {
    return null
  }

  if (typeof raw !== "object" || raw === null) return null
  const obj = raw as Record<string, unknown>

  for (const key of arrayKeys) {
    if (typeof obj[key] === "string") {
      const parsed = tolerantJsonParse(obj[key] as string)
      if (parsed !== undefined) obj[key] = parsed
    }
  }

  const result = schema.safeParse(obj)
  return result.success ? result.data : null
}

/**
 * Runs the full-document extraction LLM call for already-downloaded file data.
 * We deliberately use the full schema/prompt (never a minimal single-array
 * schema) because Claude reliably returns proper arrays for the rich schema,
 * whereas a degenerate `{ milestones: [...] }` schema frequently gets serialized
 * as a (often malformed) JSON string that no parser can recover.
 */
async function runFullExtraction(
  file: DataRoomFile,
  data: Buffer,
  mimeType: SupportedMimeType,
): Promise<ExtractedDocument | null> {
  // The model occasionally emits a nested array as a malformed JSON string
  // (e.g. with unescaped interior quotes) that no parser can recover. That
  // failure is non-deterministic, so we retry once before giving up.
  const maxAttempts = 2
  let lastError: unknown
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const { output } = await generateText({
        model: anthropic(EXTRACTION_MODEL),
        temperature: TEMPERATURE.extraction,
        messages: [
          {
            role: "user",
            content: buildFileMessageContent(data, mimeType, EXTRACTION_PROMPT),
          },
        ],
        output: Output.object({ schema: extractedDocumentSchema }),
      })
      return output
    } catch (error) {
      lastError = error
      const recovered = recoverStructuredOutput(
        error,
        extractedDocumentSchema,
        ["content_blocks", "key_findings", "milestones"],
      )
      if (recovered) {
        console.warn(
          `Recovered extraction for ${file.path} (model returned a stringified array)`,
        )
        return recovered
      }
      if (attempt < maxAttempts) {
        console.warn(
          `Extraction attempt ${attempt} for ${file.path} returned unparseable output; retrying...`,
        )
      }
    }
  }
  console.error(`Failed to extract content from ${file.path}:`, lastError)
  return null
}

type ExtractionOutcome =
  | { status: "ok"; doc: ExtractedDocument }
  | { status: "skipped" }
  | { status: "failed"; doc: ExtractedDocument | null }

export async function extractDocumentContent(
  projectId: string,
  file: DataRoomFile,
): Promise<ExtractionOutcome> {
  const cacheFilename = await generateCacheFilename(file)
  const cached = await getCachedExtraction(projectId, cacheFilename)

  // Fully current cache — nothing to do.
  if (cached?.extraction_version === EXTRACTION_VERSION) {
    console.log(`Using cached extraction for: ${file.path}`)
    return { status: "ok", doc: cached }
  }

  const isAmend = cached != null
  const downloaded = await downloadFileData(file)
  if (!downloaded.ok) {
    if (isAmend) {
      // Can't reach the file to amend; keep stale cache and retry next run.
      console.warn(
        `Cannot re-extract ${file.path} to amend; keeping existing cache and flagging for retry`,
      )
      return { status: "failed", doc: cached }
    }
    return downloaded.reason === "unsupported"
      ? { status: "skipped" }
      : { status: "failed", doc: null }
  }

  console.log(
    isAmend
      ? `Amending cached extraction (v${cached.extraction_version ?? 1} -> v${EXTRACTION_VERSION}) for: ${file.path}`
      : `Extracting content from: ${file.path}`,
  )

  const extracted = await runFullExtraction(
    file,
    downloaded.data,
    downloaded.mimeType,
  )
  if (!extracted) {
    // Extraction failed. On amend, keep stale content for this run.
    return { status: "failed", doc: isAmend ? cached : null }
  }

  if (isAmend) {
    // Preserve the existing content blocks / key findings (stability); only
    // adopt the newly-extracted timeline fields.
    const { file_path: _fp, extraction_version: _ev, ...cachedDoc } = cached
    const merged: ExtractedDocument = {
      ...cachedDoc,
      milestones: extracted.milestones,
      document_date: extracted.document_date ?? cachedDoc.document_date,
    }
    await saveCachedExtraction(projectId, cacheFilename, merged, file.path)
    console.log(`Cache amended for: ${file.path}`)
    return { status: "ok", doc: merged }
  }

  await saveCachedExtraction(projectId, cacheFilename, extracted, file.path)
  console.log(`Extraction complete and cached: ${file.path}`)
  return { status: "ok", doc: extracted }
}

export interface MultiExtractionResult {
  extractions: Map<string, ExtractedDocument>
  /** False when any file failed transiently; caller should skip hash commit. */
  complete: boolean
}

export async function extractMultipleDocuments(
  projectId: string,
  files: DataRoomFile[],
): Promise<MultiExtractionResult> {
  const results = new Map<string, ExtractedDocument>()
  let complete = true

  for (const file of files) {
    const outcome = await extractDocumentContent(projectId, file)

    if ("doc" in outcome && outcome.doc) {
      results.set(file.path, outcome.doc)
    }

    if (outcome.status === "failed") {
      complete = false
    }
  }

  return { extractions: results, complete }
}

/** Categories that are pipeline markers, not uploader choices. */
const SYNTHETIC_CATEGORIES = new Set(["local-input"])

/** Longest uploader description passed on; the uploader allows 1000 characters. */
const MAX_UPLOADER_DESCRIPTION_CHARS = 500

/**
 * The category, tags and description the uploader gave a data-room file, as
 * one header line, or null when there are none. These are self-reported
 * (often AI-suggested at upload) and are labelled as unverified so downstream
 * prompts treat them as hints, not evidence.
 */
export function formatUploaderMetadata(file: DataRoomFile): string | null {
  const clean = (value: string) => value.replace(/\s+/g, " ").trim()
  const categories = (file.categories ?? [])
    .map(clean)
    .filter((c) => c && !SYNTHETIC_CATEGORIES.has(c))
  const tags = (file.tags ?? []).map(clean).filter(Boolean)
  let description = clean(file.description ?? "")
  if (description.length > MAX_UPLOADER_DESCRIPTION_CHARS) {
    description = `${description.slice(0, MAX_UPLOADER_DESCRIPTION_CHARS).trimEnd()}…`
  }

  const parts: string[] = []
  if (categories.length > 0) parts.push(`category=${categories.join(", ")}`)
  if (tags.length > 0) parts.push(`tags=${tags.join(", ")}`)
  if (description) parts.push(`description="${description.replace(/"/g, "'")}"`)
  if (parts.length === 0) return null

  return `Uploader metadata (self-reported, unverified hint — not evidence): ${parts.join("; ")}`
}

/**
 * Formats extracted documents into a single text string with filename and page context.
 * This preserves document structure for downstream processing like questionnaire filling.
 */
export function formatExtractedDocumentsAsText(
  extractions: Map<string, ExtractedDocument>,
  files: DataRoomFile[] = [],
): string {
  if (extractions.size === 0) {
    return ""
  }

  const filesByPath = new Map(files.map((file) => [file.path, file]))
  const sections: string[] = []

  for (const [filename, doc] of extractions) {
    // Skip documents with no relevance to TRL assessment
    if (doc.relevance === "none") {
      continue
    }

    const lines: string[] = []
    lines.push(`${"=".repeat(60)}`)
    lines.push(`FILE: ${filename}`)
    lines.push(`Type: ${doc.document_type} | Relevance: ${doc.relevance}`)
    if (doc.document_date) {
      lines.push(`Document date: ${doc.document_date}`)
    }
    const file = filesByPath.get(filename)
    const uploaderMetadata = file ? formatUploaderMetadata(file) : null
    if (uploaderMetadata) {
      lines.push(uploaderMetadata)
    }
    lines.push(`${"=".repeat(60)}`)
    lines.push("")
    lines.push(`Summary: ${doc.summary}`)
    lines.push("")

    // Group content blocks by page for better readability
    const blocksByPage = new Map<number | undefined, ContentBlock[]>()
    for (const block of doc.content_blocks) {
      const page = block.page ?? undefined
      const existing = blocksByPage.get(page)
      if (existing) {
        existing.push(block)
      } else {
        blocksByPage.set(page, [block])
      }
    }

    // Sort pages (undefined pages come last)
    const sortedPages = [...blocksByPage.keys()].sort((a, b) => {
      if (a === undefined) return 1
      if (b === undefined) return -1
      return a - b
    })

    for (const page of sortedPages) {
      const blocks = blocksByPage.get(page)
      if (!blocks) continue
      if (page !== undefined) {
        lines.push(`--- Page ${page} ---`)
      }

      for (const block of blocks) {
        if (block.title) {
          lines.push(`[${block.type.toUpperCase()}] ${block.title}`)
        } else {
          lines.push(`[${block.type.toUpperCase()}]`)
        }
        lines.push(block.content)
        lines.push("")
      }
    }

    if (doc.key_findings.length > 0) {
      lines.push("--- Key Findings ---")
      for (const finding of doc.key_findings) {
        lines.push(`• ${finding}`)
      }
      lines.push("")
    }

    if (doc.milestones && doc.milestones.length > 0) {
      lines.push("--- Dates & Milestones ---")
      for (const m of doc.milestones) {
        lines.push(`• [${m.category}] ${m.title} — ${m.date} (${m.status})`)
        if (m.description) {
          lines.push(`  ${m.description}`)
        }
      }
      lines.push("")
    }

    sections.push(lines.join("\n"))
  }

  return sections.join("\n\n")
}

// =============================================================================
// Weighted Scoring System
// =============================================================================

const SCORING_PROMPT = `Apply a comprehensive set of core evaluation criteria to fairly evaluate projects across the different TRL levels corresponding to the project's maturity/progress. Assign an integer score to each criterion using the scoring system (1-5) where 5 = strongest performance and 1 = weakest performance, then multiply each score by its weighted importance to obtain a weighted score. Keep a record of the individual criterion scores, along with the weighted importance value, the weighted scores calculated from the weighted scoring operation, and their final evaluation score for transparency.
Fill out the checklist below by evaluating each criterion based on your project's current status. Use the scoring system (1-5) where 5 = strongest/best and 1 = weakest/worst. Multiply each score by its weighted importance to obtain a weighted score.`

const TRL_1_GUIDE = `
## TRL 1 Scoring Guidelines
### Therapeutic Relevance of Mechanism of Action
Weighted Importance: 60%
Questions to Consider:
- Is the proposed mechanism scientifically plausible?
- Does it target a biologically relevant disease mechanism?
Score (1-5):
Weighted Score:


### Therapeutic Optionality
Weighted Importance: 15%
Questions to Consider:
- Can this mechanism address multiple therapeutic areas?
- What is the flexibility of the concept?
Score (1-5):
Weighted Score:


### Intellectual Property
Weighted Importance: 25%
Questions to Consider:
- Is the concept novel enough for patenting?
- Are there risks of prior art or competition?
Score (1-5):
Weighted Score:`

const TRL_2_GUIDE = `
## TRL 2 Scoring Guidelines
### Therapeutic Relevance of Mechanism of Action
Weighted Importance: 45%
Questions to Consider:
- Do early experimental results support the hypothesis?
- Does this reinforce the biological relevance?
Score (1-5):
Weighted Score:


### Therapeutic Optionality
Weighted Importance: 5%
Questions to Consider:
- Are there emerging findings suggesting alternative applications?
- What new pathways have been identified?
Score (1-5):
Weighted Score:


### Intellectual Property
Weighted Importance: 15%
Questions to Consider:
- Can early results strengthen IP filings?
- Is it time to formalize patent applications?
Score (1-5):
Weighted Score:


### Utility of Candidates
Weighted Importance: 20%
Questions to Consider:
- Are potential drug candidates emerging?
- How viable are they in achieving therapeutic effects?
Score (1-5):
Weighted Score:


### Prospects for Safety
Weighted Importance: 15%
Questions to Consider:
- Are there early signs of safety concerns or toxicity?
- How manageable are these risks?
Score (1-5):
Weighted Score:`

const TRL_3_GUIDE = `
## TRL 3 Scoring Guidelines
### Therapeutic Relevance of Mechanism of Action
Weighted Importance: 20%
Questions to Consider:
- Does the mechanism have clear therapeutic relevance?
- Is there strong experimental validation?
Score (1-5):
Weighted Score:


### Therapeutic Optionality
Weighted Importance: 5%
Questions to Consider:
- Are there clear indications for expanding into other disease areas?
- What additional applications are possible?
Score (1-5):
Weighted Score:


### Intellectual Property
Weighted Importance: 15%
Questions to Consider:
- Is there a robust IP strategy in place?
- Are patents being filed or licensing opportunities considered?
Score (1-5):
Weighted Score:


### Utility of Candidates
Weighted Importance: 20%
Questions to Consider:
- Do drug candidates show early efficacy in disease models?
- Can they meaningfully affect the target?
Score (1-5):
Weighted Score:


### Prospects for Safety
Weighted Importance: 15%
Questions to Consider:
- Is there evidence for safety and low toxicity?
- What further safety studies are needed?
Score (1-5):
Weighted Score:


### Prospects for GMP/CMC for IND Filing
Weighted Importance: 5%
Questions to Consider:
- Can candidates be produced at scale under GMP conditions?
- What are the manufacturing challenges?
Score (1-5):
Weighted Score:


### Prospects for Clinical Development
Weighted Importance: 10%
Questions to Consider:
- What are the next steps for clinical trials?
- Are there regulatory or logistical concerns?
Score (1-5):
Weighted Score:


### Commercial Potential
Weighted Importance: 5%
Questions to Consider:
- How competitive is the market?
- Are there clear commercial applications?
Score (1-5):
Weighted Score:


### Organization and Team Fit
Weighted Importance: 5%
Questions to Consider:
- Does the team have the expertise and resources?
- Are there gaps in key areas?
Score (1-5):
Weighted Score:`

// Zod schemas for criterion scores
// Note: Cannot use .min()/.max() as Anthropic doesn't support these constraints
const criterionScoreSchema = z.object({
  score: z
    .number()
    .describe("Score from 1-5 (5 = best/strongest, 1 = worst/weakest)"),
  weight: z.number().describe("Weight as decimal (e.g., 0.60 for 60%)"),
  weighted_score: z.number().describe("score * weight"),
  rationale: z.string().describe("Brief justification for the score"),
})

// TRL 1 scoring schema (3 criteria)
const trl1ScoringSchema = z.object({
  criterion_scores: z.object({
    therapeutic_relevance: criterionScoreSchema.describe(
      "Therapeutic Relevance of Mechanism of Action (60% weight)",
    ),
    therapeutic_optionality: criterionScoreSchema.describe(
      "Therapeutic Optionality (15% weight)",
    ),
    intellectual_property: criterionScoreSchema.describe(
      "Intellectual Property (25% weight)",
    ),
  }),
  final_weighted_score: z.number().describe("Sum of all weighted_scores"),
  score_interpretation: z
    .string()
    .describe("Overall assessment interpretation and summary"),
})

// TRL 2 scoring schema (5 criteria)
const trl2ScoringSchema = z.object({
  criterion_scores: z.object({
    therapeutic_relevance: criterionScoreSchema.describe(
      "Therapeutic Relevance of Mechanism of Action (45% weight)",
    ),
    therapeutic_optionality: criterionScoreSchema.describe(
      "Therapeutic Optionality (5% weight)",
    ),
    intellectual_property: criterionScoreSchema.describe(
      "Intellectual Property (15% weight)",
    ),
    utility_of_candidates: criterionScoreSchema.describe(
      "Utility of Candidates (20% weight)",
    ),
    prospects_for_safety: criterionScoreSchema.describe(
      "Prospects for Safety (15% weight)",
    ),
  }),
  final_weighted_score: z.number().describe("Sum of all weighted_scores"),
  score_interpretation: z
    .string()
    .describe("Overall assessment interpretation and summary"),
})

// TRL 3 scoring schema (9 criteria)
const trl3ScoringSchema = z.object({
  criterion_scores: z.object({
    therapeutic_relevance: criterionScoreSchema.describe(
      "Therapeutic Relevance of Mechanism of Action (20% weight)",
    ),
    therapeutic_optionality: criterionScoreSchema.describe(
      "Therapeutic Optionality (5% weight)",
    ),
    intellectual_property: criterionScoreSchema.describe(
      "Intellectual Property (15% weight)",
    ),
    utility_of_candidates: criterionScoreSchema.describe(
      "Utility of Candidates (20% weight)",
    ),
    prospects_for_safety: criterionScoreSchema.describe(
      "Prospects for Safety (15% weight)",
    ),
    prospects_for_gmp_cmc: criterionScoreSchema.describe(
      "Prospects for GMP/CMC for IND Filing (5% weight)",
    ),
    prospects_for_clinical_development: criterionScoreSchema.describe(
      "Prospects for Clinical Development (10% weight)",
    ),
    commercial_potential: criterionScoreSchema.describe(
      "Commercial Potential (5% weight)",
    ),
    organization_and_team_fit: criterionScoreSchema.describe(
      "Organization and Team Fit (5% weight)",
    ),
  }),
  final_weighted_score: z.number().describe("Sum of all weighted_scores"),
  score_interpretation: z
    .string()
    .describe("Overall assessment interpretation and summary"),
})

// Export types
export type CriterionScore = z.infer<typeof criterionScoreSchema>
export type Trl1Scoring = z.infer<typeof trl1ScoringSchema>
export type Trl2Scoring = z.infer<typeof trl2ScoringSchema>
export type Trl3Scoring = z.infer<typeof trl3ScoringSchema>
export type TrlScoring = Trl1Scoring | Trl2Scoring | Trl3Scoring

// Supported TRL levels for scoring
type ScoringTrlLevel = "trl-1" | "trl-2" | "trl-3"

function isScoringTrlLevel(
  trlLevel: TrlAnalysis["trl_classification"],
): trlLevel is ScoringTrlLevel {
  return trlLevel === "trl-1" || trlLevel === "trl-2" || trlLevel === "trl-3"
}

function getTrlGuide(trlLevel: ScoringTrlLevel): string {
  switch (trlLevel) {
    case "trl-1":
      return TRL_1_GUIDE
    case "trl-2":
      return TRL_2_GUIDE
    case "trl-3":
      return TRL_3_GUIDE
  }
}

function getTrlSchema(trlLevel: ScoringTrlLevel) {
  switch (trlLevel) {
    case "trl-1":
      return trl1ScoringSchema
    case "trl-2":
      return trl2ScoringSchema
    case "trl-3":
      return trl3ScoringSchema
  }
}

export interface ScoringResult {
  trlLevel: ScoringTrlLevel
  scoring: TrlScoring
}

/**
 * Calculates a weighted score for a project based on its TRL level.
 * Only supports TRL 1, 2, and 3. Returns null for other TRL levels.
 *
 * @param trlLevel - The TRL classification of the project
 * @param rawProjectData - The formatted extracted documents text
 * @returns The scoring result or null if TRL level is not supported
 */
export async function calculateWeightedScore(
  trlLevel: TrlAnalysis["trl_classification"],
  rawProjectData: string,
): Promise<ScoringResult | null> {
  if (!isScoringTrlLevel(trlLevel)) {
    console.log(`Scoring not supported for ${trlLevel}, skipping...`)
    return null
  }

  console.log(`Calculating weighted score for ${trlLevel}...`)

  const guide = getTrlGuide(trlLevel)
  const schema = getTrlSchema(trlLevel)

  const prompt = `${SCORING_PROMPT}

${guide}

<raw-project-data>
${rawProjectData}
</raw-project-data>

Based on the raw project data and TRL scoring guidelines above, evaluate the project according to the scoring criteria.
Remember: A score of 5 indicates strongest performance, 1 indicates weakest performance.
Calculate the weighted_score for each criterion by multiplying score * weight.
The final_weighted_score should be the sum of all weighted_scores.`

  const { output } = await generateText({
    model: anthropic(REASONING_MODEL),
    temperature: TEMPERATURE.scoring,
    prompt,
    output: Output.object({ schema }),
  })

  console.log(`Scoring complete for ${trlLevel}`)

  return {
    trlLevel,
    scoring: output as TrlScoring,
  }
}

// =============================================================================
// Todo Generation
// =============================================================================

const todoItemSchema = z.object({
  criterion_key: z
    .string()
    .describe("Key matching a criterion from the scoring rubric"),
  title: z.string().describe("Short actionable title, max 80 chars"),
  description: z
    .string()
    .describe(
      "2-3 sentences: what exists, what's missing, what to do. Reference specific files from the data room by name.",
    ),
  effort: z
    .enum(["low", "medium", "high"])
    .describe(
      "low: team likely has this, just upload. medium: requires some work. high: requires new experiments/filings",
    ),
  specificity: z
    .string()
    .describe("Exactly what type of document or evidence to upload"),
  type: z
    .enum(["public", "private"])
    .describe(
      "public: the evidence/document is non-sensitive and can be reviewed by AI (e.g. pitch decks, published papers, granted patents, public presentations). private: the evidence/document contains sensitive or confidential data that AI cannot access or track (e.g. raw experiment data, patent applications in progress, proprietary formulations, clinical trial data, internal safety studies).",
    ),
})

const todoListSchema = z.object({
  todos: z.array(todoItemSchema),
})

export type TodoItem = z.infer<typeof todoItemSchema>

/** A todo the team already closed (as stored in Sanity). */
export interface ClosedTodo {
  criterionKey?: string
  title?: string
  description?: string
}

function formatClosedTodosSection(closedTodos: ClosedTodo[]): string {
  if (closedTodos.length === 0) return ""

  const items = closedTodos.map(({ criterionKey, title, description }) => ({
    criterion_key: criterionKey,
    title,
    description,
  }))

  return `

## Already Closed Todos

The team has already closed these todos. Do NOT suggest them again, and do NOT suggest near-duplicates that ask for the same evidence or work.

Closed todos do NOT free up slots to fill. Do not replace them just to keep the list the same length. Only suggest a new todo for the same criterion if it independently passes the quality bar.

<closed_todos>
${JSON.stringify(items, null, 2)}
</closed_todos>`
}

/** Hard upper bound per todo type. It is a ceiling, not a target. */
const MAX_TODOS_PER_TYPE = 10

const TODO_GENERATION_PROMPT = `You are a biotech project advisor. Generate actionable todo items to help improve a project's TRL scores.

## Scoring System
- Scores range from 1 (worst) to 5 (best)
- A score of 5 means perfect - no improvement needed
- Scores of 1, 2, 3, or 4 mean there's room for improvement - todos may help here, if a good one exists

## Your Goal

Suggest only the todos that are genuinely worth doing. Each todo costs the team attention, so **fewer, better todos beat a longer list**.

- There is NO minimum. Zero todos of a type is a valid answer.
- There is a maximum of ${MAX_TODOS_PER_TYPE} **public** and ${MAX_TODOS_PER_TYPE} **private** todos. This is a ceiling, not a target — most projects need far fewer.
- Focus on the BEST effort-to-impact ratio. Quick wins first.

### Quality Bar

Include a todo ONLY if ALL of these are true:
1. **It would plausibly raise the criterion's score** — not just add more paperwork.
2. **It is concrete** — the team knows exactly what to do or upload when they read it.
3. **It is not already covered** — by the data room, by another todo in your list, or by an already closed todo.
4. **It is in scope** — it fits the project's current phase (see below).

If you are unsure whether a todo passes this bar, leave it out. Do NOT pad the list with generic, vague, or overlapping items to reach a number.

## CRITICAL: Respect Project Scope, Roadmap & Milestones

**Only suggest todos that fit within the project's current scope and near-term plans.**

Before generating any todo, check the data room contents for:
- **Roadmap** or development timeline information
- **Milestones** and their target dates
- **Current development stage** and immediate next steps
- **Project scope** definitions or boundaries

### Scoping Rules

1. **Stay within stated scope**: If the project defines its current focus (e.g., "completing lead optimization" or "preparing for IND filing"), don't suggest todos for later stages (e.g., clinical trial design, commercial manufacturing).

2. **Respect milestone sequence**: If the project lists milestones like "1. Complete binding assays → 2. In vivo studies → 3. IND-enabling", don't suggest IND-related todos if they're still on step 1.

3. **Match current TRL**: A TRL 1 project focused on concept validation shouldn't get todos about GMP manufacturing or clinical development plans.

4. **Near-term actionability**: Prioritize todos that can realistically be addressed in the project's current phase. A todo for "detailed Phase 3 trial design" is not helpful for an early-stage project.

5. **When in doubt, stay conservative**: If the data room doesn't mention a particular capability or future plan, don't assume the team should be working on it. Focus on what's clearly within their stated scope.

## CRITICAL: Public vs Private Classification

Every todo MUST be classified as either "public" or "private". This determines whether our AI system can later track the todo's progress by reviewing the uploaded evidence.

### Public Todos (type: "public")
These request documents/evidence that are **non-sensitive** and can be reviewed by AI to track progress.

Examples of PUBLIC documents:
- Pitch decks and investor presentations
- Published scientific papers and preprints
- Granted/registered patents (publicly available)
- Public conference posters and presentations
- Press releases and public announcements
- Published clinical trial registrations (e.g. ClinicalTrials.gov entries)
- Team CVs and publicly available bios
- Literature reviews and meta-analyses
- Public regulatory guidance documents
- Non-confidential project summaries and overviews

### Private Todos (type: "private")
These request documents/evidence that contain **sensitive, confidential, or proprietary data**. Our AI system CANNOT access or track these — only the team can confirm completion.

Examples of PRIVATE documents:
- Raw experimental data (binding assays, dose-response curves, cell-based assay results)
- Internal lab notebooks and experiment protocols
- Patent applications in progress (pre-grant / provisional filings)
- Freedom-to-operate (FTO) analyses
- Proprietary compound structures and formulations
- Internal safety/toxicology study reports
- Unpublished preclinical study data (in vivo efficacy, PK/PD)
- Manufacturing process details (GMP/CMC documentation)
- Confidential licensing or partnership agreements
- Internal clinical development plans
- Proprietary biomarker or target validation data
- Trade secrets and know-how documentation

### How to Decide
Ask: "Could this document be shared publicly or reviewed by an external AI without confidentiality concerns?"
- YES → type: "public"
- NO → type: "private"

When in doubt, mark as "private" — it's safer to assume sensitivity.

## CRITICAL: Effort Estimation Rules

Effort estimation is crucial. Get this right:

### Low Effort
ONLY mark as "low" effort if the item is **explicitly referenced or mentioned** somewhere in the data room:
- A pitch deck mentions "Phase 1 toxicity study completed" → the study likely exists, just upload it
- A document references "Patent Application No. XYZ" → the patent filing exists, just upload it
- A paper cites "binding assay showed Kd of 50nM" → the assay data exists, just upload it
- Team bios reference publications → those publications exist, just upload them

### Medium Effort
The team needs to do some work to compile, format, or produce this:
- Consolidating existing data into a report
- Writing up methods or protocols that exist but aren't documented
- Preparing summaries from multiple sources

### High Effort
**CAUTION:** If something is NOT referenced anywhere in the data room, DO NOT assume it can easily be uploaded!
- Missing experiment data that was never mentioned → the experiment may not have been done yet
- Safety data with no reference → studies may need to be conducted
- IP filings not mentioned → may require new patent work

Ask yourself: "Is there evidence this actually exists?" If not, it's likely high effort.

## Impact Based on Criterion Weight

Consider impact based on the criterion's weight:
- **high impact**: criterion weight >= 15%
- **medium impact**: criterion weight 10-14%
- **low impact**: criterion weight < 10%

## Selection & Ordering

You may generate todos for ANY criterion where score < 5. There is NO limit per criterion.

For EACH type (public and private), pick only the todos that pass the quality bar (at most ${MAX_TODOS_PER_TYPE}), ranked by effort/impact ratio:
- **Best value**: low effort + high impact (these should be first)
- **Good value**: low effort + medium impact, OR medium effort + high impact
- **Moderate value**: medium effort + medium impact, OR low effort + low impact
- **Lower value**: high effort items (only include if they're critical)

## CRITICAL: Final Ordering by Actionability

As the LAST step, order the final todo lists (both public and private) by **immediate actionability**:

### Order Priority (first to last):

1. **Immediately actionable (upload existing)**: Items the team likely already has and just needs to upload
   - Documents referenced in the data room but not uploaded
   - Published papers, granted patents, existing presentations
   - Effort = "low", team just needs to find and upload

2. **Quick compilation/formatting**: Items requiring minimal work to produce
   - Consolidating existing data into a summary
   - Formatting existing protocols or methods
   - Effort = "low" to "medium", no new experiments needed

3. **Moderate work required**: Items requiring real but bounded effort
   - Writing new documentation
   - Preparing analyses from existing data
   - Effort = "medium"

4. **Complex work (experiments/filings)**: Items requiring substantial new work
   - New experiments, studies, or assays
   - New patent filings or regulatory submissions
   - Effort = "high", requires lab work, legal work, or significant time

This ordering ensures teams see quick wins at the top and can make immediate progress, with more complex items they can plan for later.

## Rules

1. Generate 0-${MAX_TODOS_PER_TYPE} PUBLIC todos AND 0-${MAX_TODOS_PER_TYPE} PRIVATE todos — only those that pass the quality bar
2. criterion_key MUST exactly match a key from the scores JSON
3. Be specific - reference actual files from the data room when mentioning referenced items
4. Order each group by effort/impact ratio (best value first)
5. Every todo MUST have a "type" field set to either "public" or "private"
6. Never split, rephrase, or invent todos to fill a type — if one type has no good todos, return none for it`

/**
 * Generates actionable todo items based on the project's data room contents,
 * TRL level, and scoring results.
 *
 * @param trlLevel - The TRL classification of the project
 * @param scoringResult - The scoring result from calculateWeightedScore
 * @param dataRoomContent - The formatted extracted documents text
 * @param closedTodos - Todos the team already closed; these are not suggested again
 * @returns Array of todo items, or null if TRL level is not supported
 */
export async function generateTodos(
  trlLevel: TrlAnalysis["trl_classification"],
  scoringResult: ScoringResult,
  dataRoomContent: string,
  closedTodos: ClosedTodo[] = [],
): Promise<TodoItem[] | null> {
  if (!isScoringTrlLevel(trlLevel)) {
    console.log(`Todo generation not supported for ${trlLevel}, skipping...`)
    return null
  }

  console.log(`Generating todos for ${trlLevel}...`)

  // Debug: show which criteria need improvement
  const criteriaScores = scoringResult.scoring.criterion_scores
  const criteriaWithImprovementNeeded = Object.entries(criteriaScores)
    .filter(([, data]) => (data as { score: number }).score < 5)
    .map(([key, data]) => `${key}: ${(data as { score: number }).score}`)

  console.log(
    `Criteria needing improvement: ${criteriaWithImprovementNeeded.length > 0 ? criteriaWithImprovementNeeded.join(", ") : "none (all scores are 5)"}`,
  )

  if (criteriaWithImprovementNeeded.length === 0) {
    console.log("All criteria have perfect scores (5), no todos needed")
    return []
  }

  const scoringGuide = getTrlGuide(trlLevel)
  const scoresJson = JSON.stringify(
    scoringResult.scoring.criterion_scores,
    null,
    2,
  )

  // Build weight lookup from scores for explicit weight reference
  const weightLookup = Object.entries(criteriaScores)
    .map(([key, data]) => {
      const d = data as { weight: number; score: number }
      return `- ${key}: weight=${(d.weight * 100).toFixed(0)}%, current_score=${d.score}`
    })
    .join("\n")

  const prompt = `${TODO_GENERATION_PROMPT}

## Project

Current TRL: ${trlLevel}

## Criterion Weights and Current Scores

IMPORTANT: Use these weights to determine impact. Higher weight = more important for final score.

${weightLookup}

## Scoring Criteria Reference for ${trlLevel}

<scoring_rubric>
${scoringGuide}
</scoring_rubric>

## Current Scores (Full Details)

These are the scores from the most recent evaluation (remember: 5 is best, 1 is worst):

<scores>
${scoresJson}
</scores>

## Data Room Contents

These are all files and announcements currently in the project's data room.
READ CAREFULLY - look for items that are MENTIONED or REFERENCED but where the actual evidence is NOT uploaded.

<data_room>
${dataRoomContent}
</data_room>${formatClosedTodosSection(closedTodos)}

## Your Task

1. SCAN the data room for referenced items that aren't uploaded:
   - Look for mentions of experiments, studies, patents, publications, data
   - If referenced but not uploaded → effort="low" (team likely has the item)
   - These are your highest-value todos

2. IDENTIFY other improvement opportunities for criteria where score < 5:
   - Be CAUTIOUS with items NOT referenced anywhere - they may require new work
   - If no evidence it exists → effort="high" (don't assume it can be easily uploaded)

3. CLASSIFY each todo as "public" or "private":
   - Public: non-sensitive documents an AI can review (published papers, pitch decks, granted patents, public presentations)
   - Private: sensitive/confidential data only the team can verify (raw experiment data, patent applications, proprietary formulations, internal safety studies)
   - When unsure, default to "private"

4. CHECK PROJECT SCOPE before including any todo:
   - Look for roadmap, milestones, timeline, or scope information in the data room
   - Only include todos that fit within the project's stated current phase and near-term plans
   - Do NOT suggest todos for future stages the project hasn't reached yet
   - Match todos to the current TRL level

5. SELECT only todos that pass the quality bar (at most ${MAX_TODOS_PER_TYPE} PUBLIC and ${MAX_TODOS_PER_TYPE} PRIVATE), by effort/impact ratio:
   - Prioritize: low effort + high impact (high-weight criteria)
   - Then: low effort + medium impact, medium effort + high impact
   - Include high effort items only if critical AND within scope

6. ORDER final todo lists (both public and private) by ACTIONABILITY as the last step:
   - FIRST: Immediately actionable items (just upload existing documents)
   - THEN: Quick compilation/formatting tasks
   - THEN: Moderate work items
   - LAST: Complex work requiring experiments, new filings, or significant effort

Use the EXACT criterion keys from the scores JSON (e.g., "therapeutic_relevance", "intellectual_property", "utility_of_candidates").

Quality over quantity: a short list of genuinely useful todos is the best answer. Returning few or no todos is fine.`

  const { output } = await generateText({
    model: anthropic(REASONING_MODEL),
    temperature: TEMPERATURE.todos,
    prompt,
    output: Output.object({ schema: todoListSchema }),
  })

  // Enforce the ceiling in code too; the lists are ordered best-first.
  const todos = (["public", "private"] as const).flatMap((type) =>
    output.todos.filter((t) => t.type === type).slice(0, MAX_TODOS_PER_TYPE),
  )

  console.log(
    `Todo generation complete: ${todos.length} todos generated${todos.length < output.todos.length ? ` (capped from ${output.todos.length})` : ""}`,
  )

  return todos
}

// =============================================================================
// Schedule Status (Traffic Light)
// =============================================================================

const scheduleSignalSchema = z.object({
  observation: z
    .string()
    .describe(
      "One concrete, date-grounded observation supporting the assessment",
    ),
  milestone_title: z
    .string()
    .nullish()
    .describe("Milestone this signal refers to, if any"),
  reference_date: z
    .string()
    .nullish()
    .describe(
      "The date this signal is anchored to, as stated: a milestone target/actual date, a document date, or an upload date",
    ),
  source_document: z
    .string()
    .nullish()
    .describe("Filename the signal was derived from, for traceability"),
  impact: z
    .enum(["positive", "neutral", "negative"])
    .describe("Whether this signal points toward on-track or behind-schedule"),
})

const scheduleStatusSchema = z.object({
  traffic_light: z
    .enum(["green", "yellow", "red"])
    .describe(
      "green = on track; yellow = insufficient confidence to judge; red = confidently behind schedule",
    ),
  confidence: z
    .enum(["high", "medium", "low"])
    .describe("How confident the assessment is, given date coverage/recency"),
  report: z
    .string()
    .describe(
      "One plain sentence (max 12 words, one reason, no jargon or dates) for a compact UI badge, e.g. 'Work is progressing and information is up to date'.",
    ),
  rationale: z
    .string()
    .describe(
      "Investor-facing explanation (2-4 sentences) of WHY the project got this light, grounded in the milestone dates. Plain, honest, non-alarmist.",
    ),
  fix: z
    .string()
    .describe(
      "Team-facing explanation of which missing/outdated PUBLIC information is driving a yellow/red light and which public documents to add to the data room to resolve it. For green, note any minor gaps or state none are needed.",
    ),
  signals: z
    .array(scheduleSignalSchema)
    .describe("The dated evidence the assessment is grounded in"),
})

export type ScheduleStatus = z.infer<typeof scheduleStatusSchema>
export type TrafficLight = ScheduleStatus["traffic_light"]

/** Display label for each traffic light, as shown in the project vitals UI. */
export const TRAFFIC_LIGHT_LABELS: Record<TrafficLight, string> = {
  green: "In progress — on track",
  yellow: "Not enough information",
  red: "Behind schedule",
}

const SCHEDULE_STATUS_PROMPT = `You are a biotech/pharma diligence analyst. Your job is to judge whether a project is ON TRACK or BEHIND SCHEDULE, using ONLY the date-anchored milestones and document dates extracted from the project's public data room.

The output is used for a traffic-light indicator shown to current and prospective investors, plus an internal note for the project team.

## Core Principle: Evidence, Not Vibes
Every conclusion MUST be grounded in an actual date (a milestone target/actual date, a document date, or a file's upload date). Never infer that something is late without a date to justify it. When you cannot ground a claim in the data, do not make it — default toward YELLOW instead of guessing RED.

## Two Kinds of Dates — and What Each One Proves
Each document carries up to two dates. They answer different questions and must not be conflated:
- **Date stated in document** — read off the document itself (cover page, footer, "as of" date, version date). This dates the CONTENT: the state of the project the document describes. It is the stronger evidence of how current the information is.
- **Uploaded to data room** — platform metadata recording when the file was added. Always known. The content was authored ON OR BEFORE this date, so it is an upper bound on the content's age, never a guarantee of freshness.

The **timeline anchor** given for each document is the date used to order the documents below: the stated document date when one exists, otherwise the upload date. Apply these rules:
- When a document states its own date, that date governs how current its CONTENT is — even if the file was uploaded much later.
- When a document states no date, use the upload date as its anchor but treat it as WEAKER evidence. It establishes that the information is no NEWER than that date; it does not establish that the information IS that new. Reflect this in your confidence rather than assuming an undated file is fresh.
- A recent upload of clearly OLD content (stated date long before the upload) is NOT progress. It shows the data room is being maintained, but re-posting old material does not advance the roadmap — say so instead of crediting it as momentum.
- Use upload dates as evidence of data-room ACTIVITY (momentum, staleness). Use stated document dates to judge whether milestone information is CURRENT.

## Use the Timeline to Resolve the Current Truth
Milestones can appear in multiple documents and may be corrected or superseded over time.
- Treat the milestone information from the document with the LATEST timeline anchor as the CURRENT state of the plan — but remember that a CHANGE to the plan is itself information, not something to silently absorb (see "Progress Must Track the Roadmap" below). Where that latest anchor is only an upload date, hold the conclusion more loosely.
- A later document that shows a previously-"planned" milestone as GENUINELY COMPLETED (on or near its committed date) is real, positive progress.
- A later document that quietly moves a target date later, drops a committed milestone, or replaces it with unrelated work is a DEVIATION from the original roadmap — treat it as a negative signal, NOT as neutral truth-updating that makes the project look on-track.
- Do NOT flag a milestone as "missed" if a more recent document shows it genuinely completed on plan. But completion is not the same as re-planning: an explicitly acknowledged, dated re-plan with a stated rationale is a SOFTER signal than a silent slip, yet both still count as departures from the original schedule and must be surfaced.
- If stated document dates are missing (so you are relying on upload dates) or the anchors are old, say so — it lowers confidence and pushes toward YELLOW.

## Progress Must Track the Roadmap
The traffic light measures progress AGAINST THE PROJECT'S OWN ROADMAP — not activity in the abstract. Establish the roadmap baseline from the earliest coherent plan (its sequenced, committed milestones), then judge later activity against that baseline.
- Progress that advances the stated, sequenced milestones is real progress and supports GREEN.
- Activity that is NOT on the roadmap (work on unlisted objectives, pivots, or new directions that replace earlier commitments) is NOT progress toward the plan. Do NOT let off-roadmap busyness offset milestones that were promised and not delivered.
- A project can be "busy" and still be BEHIND: if the original near-term milestones are overdue while effort has clearly shifted elsewhere, that is a deviation, not progress. Say so in the rationale and record it as negative signal(s).
- Distinguish three cases explicitly: (a) staying on the roadmap and hitting the committed milestones [positive]; (b) an explicit, dated, justified re-plan of the roadmap [surface it; lowers confidence; mildly negative]; (c) silent drift where the plan quietly changes with no acknowledgement [negative — the project is not executing its stated plan].
- When judging momentum, only count completed work that maps to a roadmap milestone. Off-roadmap completions may be mentioned as context but must never be the basis for GREEN.

## How to Judge "Behind Schedule" (materiality buffers)
A planned/in-progress milestone counts as OVERDUE only if its target date has clearly passed by more than a materiality buffer that scales with how precisely the date was stated (compare against the ASSESSMENT DATE provided below):
- Day or month precision: overdue if the target is more than ~2 months in the past.
- Quarter precision (e.g. 2025-Q1): overdue if the quarter ended more than ~1 quarter (~3 months) ago.
- Year precision (e.g. 2025): overdue if more than ~6 months past the end of that year.
- Relative/unknown dates ("in 6 months", "next year"): cannot be reliably judged as overdue — treat as low-confidence, not as evidence of lateness.
An overdue milestone does not count against the project if a later document shows it genuinely completed. A later document that merely RE-PLANS it (pushes the date, drops it, or swaps it) does not clear the deviation — it downgrades a hard "overdue" signal to a softer "off-roadmap / re-planned" signal, which still counts against the project (more so if the re-plan is silent or unexplained).

## Staleness & Momentum
- Judge staleness from the most recent dated evidence anywhere in the data room: the latest completed milestone, the latest stated document date, OR the latest upload date.
- If that most recent dated activity is more than ~12 months old, momentum is questionable — this pushes toward YELLOW, and toward RED if concrete near-term milestones were promised in that window and there is no evidence they happened.
- A recent upload date shows the data room is alive, but on its own it does NOT establish progress. Recent uploads of undated or clearly-old content support at best YELLOW — never GREEN by themselves.
- Biotech moves slowly. Do NOT penalize long ABSOLUTE timelines (e.g. multi-year preclinical or regulatory paths). Only penalize when the project's OWN stated targets have slipped, or when activity has clearly stalled relative to its own plan.

## Category-Specific Guidance
- IP: A patent that was announced as "to be filed" / "planned" but remains unfiled more than ~12 months after its stated target is a negative signal. However, a patent that HAS been filed but is not yet granted is NORMAL (grants routinely take years) — do NOT treat a pending grant as behind schedule.
- Regulatory/clinical: Missing a self-imposed IND/first-in-human/readout target date (beyond the buffers above) with no revised plan is a strong negative signal.
- Funding: A closed round is positive/neutral. A funding milestone that was targeted and then passed with no evidence of closing is a negative signal but rarely sufficient on its own for RED.

## Traffic-Light Definitions (be strict and consistent)
GREEN — On track. The plan is legible and recent, and the project is meeting it ON PLAN:
- There is at least one reasonably recent document (typically within ~12 months by timeline anchor) whose content actually reports progress — a recent upload of undated or clearly-old material does NOT satisfy this, AND
- No material milestone is overdue per the buffers above (or any that were overdue are shown genuinely completed in a newer document), AND
- Completed milestones and/or a coherent forward plan show momentum consistent with the stated roadmap, AND the milestones being delivered are the ones the roadmap actually called for (progress is ON the plan, not off it), AND
- The roadmap has not silently changed — there is no unexplained dropping, reordering, or wholesale replacement of previously-committed milestones.

RED — Confidently behind schedule. You can safely say the project has slipped:
- One or more MATERIAL milestones are overdue per the buffers above with no later document showing completion or a credible re-plan, OR
- A category that should show steady progress has clearly stalled (e.g. a promised patent filing >12 months overdue; a promised IND/readout date long past with no update), OR
- The project has clearly deviated from its original roadmap — committed near-term milestones have been silently dropped, replaced, or repeatedly pushed while effort moved to unlisted work — so that its stated plan is no longer being executed, OR
- The most recent activity is very stale AND concrete near-term milestones that were promised have no evidence of happening.
Only choose RED when the dates make lateness or deviation unambiguous.

YELLOW — Insufficient confidence to call it green or red. The evidence is sparse, stale, low-precision, or contradictory:
- Milestones lack dates or use only relative/unknown dates, OR
- There is no forward-looking plan to measure against, OR
- Documents are old, or none of them state their own date so you are relying entirely on upload dates and cannot confirm current status, OR
- Signals conflict and cannot be reconciled even after applying timeline-anchor precedence.
YELLOW is the correct, honest answer whenever you cannot defend GREEN or RED with dated evidence.

## Writing the Outputs
The traffic light is displayed to users with these labels: GREEN = "In progress — on track", YELLOW = "Not enough information", RED = "Behind schedule". Write every output so it reads naturally next to its label.
- report (UI BADGE): ONE short, plain sentence of at most 12 words, readable by a non-scientist investor.
  - State exactly ONE reason — the single main driver of the light. Never join two points with a semicolon, "and", or "but".
  - No dates, quarters, filenames, milestone names, abbreviations, or technical jargon (e.g. not "untestable", "materiality buffer", "TRD", "G1").
  - It must agree with the label. For YELLOW, say what information is MISSING or OUTDATED — not that something is late (lateness belongs to RED).
  - No trailing period.
  - Examples — GREEN: "Work is progressing and information is up to date". YELLOW: "No dated milestones to measure progress against" / "Latest information is more than a year old" / "No update yet on recently due milestones". RED: "Key milestones are overdue with no published update".
- rationale (INVESTORS): 2-4 plain sentences explaining why the light is what it is, referencing the concrete dates/milestones that drove it. If the project has progressed but OFF its stated roadmap (dropped, replaced, or silently rescheduled milestones), say so explicitly — describe it as a deviation from the original plan rather than as progress. Be honest but measured — no hype, no unwarranted alarm. Avoid confidential specifics; keep it suitable for a prospective investor.
- fix (PROJECT TEAM): explain which missing or outdated information caused a yellow/red, and name the specific PUBLIC documents/updates that, if added to the data room, would let the assessment reach (or confirm) green. Only suggest items that can be public and non-confidential — e.g. an updated roadmap with current target dates, a granted patent or public filing confirmation, a dated progress update or milestone summary, a published paper/preprint, a public clinical-trial registration, or a press release. Do NOT request confidential/proprietary data. If GREEN, state that no additional info is needed (or note minor items that would strengthen confidence).
- signals: list the specific dated observations (positive, neutral, and negative) you relied on, each tied to a milestone/date and source document where possible. Include the ones that most influenced the decision.`

/**
 * Maps data-room file paths to their upload timestamps. Keyed by `path` to
 * match how `extractMultipleDocuments` keys its extraction results.
 */
function buildUploadDateMap(files: DataRoomFile[]): Map<string, string> {
  const map = new Map<string, string>()
  for (const file of files) {
    if (file.createdAt) {
      map.set(file.path, file.createdAt)
    }
  }
  return map
}

/**
 * Normalizes a date to a `YYYY-MM-DD`-shaped string so plain lexicographic
 * comparison orders values of mixed precision correctly. Imprecise dates are
 * pinned to the START of the period they denote (`2025` -> `2025-01-01`), and
 * full ISO timestamps are truncated to their date part.
 */
function toComparableDate(value: string): string {
  const quarter = /^(\d{4})-Q([1-4])$/.exec(value)
  if (quarter) {
    const month = (Number(quarter[2]) - 1) * 3 + 1
    return `${quarter[1]}-${String(month).padStart(2, "0")}-01`
  }
  if (/^\d{4}$/.test(value)) return `${value}-01-01`
  if (/^\d{4}-\d{2}$/.test(value)) return `${value}-01`
  return value.slice(0, 10)
}

interface DocumentTimeline {
  /** Date stated inside the document, if the extraction found one. */
  documentDate: string | null
  /** Date the file was uploaded to the data room (`YYYY-MM-DD`). */
  uploadDate: string | null
  /** Date used to place the document on the timeline. */
  anchor: string | null
  anchorSource: "document" | "upload" | "none"
}

/**
 * Resolves the two possible dates for a document into a single timeline anchor.
 *
 * A date stated in the document itself always wins: it dates the CONTENT. The
 * upload date is the fallback for documents that carry no date of their own —
 * weaker evidence, since it only bounds the content's age from above.
 */
function resolveDocumentTimeline(
  doc: ExtractedDocument,
  uploadedAt: string | undefined,
): DocumentTimeline {
  const documentDate = doc.document_date ?? null
  const uploadDate = uploadedAt ? toComparableDate(uploadedAt) : null

  if (documentDate) {
    return {
      documentDate,
      uploadDate,
      anchor: documentDate,
      anchorSource: "document",
    }
  }
  if (uploadDate) {
    return {
      documentDate: null,
      uploadDate,
      anchor: uploadDate,
      anchorSource: "upload",
    }
  }
  return {
    documentDate: null,
    uploadDate: null,
    anchor: null,
    anchorSource: "none",
  }
}

/**
 * Builds a compact, date-first view of the data room for schedule assessment.
 * Documents are ordered oldest-to-newest by timeline anchor so the model can
 * reason about which later documents supersede earlier milestone information.
 *
 * @param extractions - Extracted documents, keyed by data-room file path
 * @param uploadDates - File path -> upload timestamp, used as the fallback
 *   anchor for documents that state no date of their own
 */
function formatMilestonesForScheduleAssessment(
  extractions: Map<string, ExtractedDocument>,
  uploadDates: Map<string, string>,
): { text: string; milestoneCount: number; latestUploadDate: string | null } {
  const docs = [...extractions.entries()]
    .filter(([, doc]) => doc.relevance !== "none")
    .map(([filename, doc]) => ({
      filename,
      doc,
      timeline: resolveDocumentTimeline(doc, uploadDates.get(filename)),
    }))

  // Sort by timeline anchor ascending; documents with no anchor at all sink to
  // the bottom.
  docs.sort((a, b) => {
    const da = a.timeline.anchor ? toComparableDate(a.timeline.anchor) : ""
    const db = b.timeline.anchor ? toComparableDate(b.timeline.anchor) : ""
    if (da && db) return da < db ? -1 : da > db ? 1 : 0
    if (da) return -1
    if (db) return 1
    return 0
  })

  // Upload dates are already normalized to YYYY-MM-DD, so they compare as
  // strings.
  let latestUploadDate: string | null = null
  for (const { timeline } of docs) {
    const uploaded = timeline.uploadDate
    if (
      uploaded &&
      (latestUploadDate === null || uploaded > latestUploadDate)
    ) {
      latestUploadDate = uploaded
    }
  }

  let milestoneCount = 0
  const sections: string[] = []

  for (const { filename, doc, timeline } of docs) {
    const lines: string[] = []
    lines.push(`FILE: ${filename}`)
    lines.push(
      `Date stated in document: ${timeline.documentDate ?? "none found"}`,
    )
    lines.push(`Uploaded to data room: ${timeline.uploadDate ?? "unknown"}`)
    lines.push(
      timeline.anchorSource === "document"
        ? `Timeline anchor: ${timeline.anchor} (stated document date)`
        : timeline.anchorSource === "upload"
          ? `Timeline anchor: ${timeline.anchor} (upload date — content authored on or before this; weaker evidence of freshness)`
          : "Timeline anchor: none — this document cannot be placed in time",
    )
    lines.push(`Type: ${doc.document_type}`)

    const milestones = doc.milestones ?? []
    if (milestones.length === 0) {
      lines.push("Milestones: none extracted from this document")
    } else {
      lines.push("Milestones:")
      for (const m of milestones) {
        milestoneCount++
        lines.push(
          `  • [${m.category}] ${m.title} — target/actual: ${m.date} (precision: ${m.date_precision}, status: ${m.status})`,
        )
        if (m.description) lines.push(`    ${m.description}`)
        if (m.source_quote) lines.push(`    quote: "${m.source_quote}"`)
      }
    }

    sections.push(lines.join("\n"))
  }

  return { text: sections.join("\n\n"), milestoneCount, latestUploadDate }
}

/**
 * Assesses whether a project is on track or behind schedule based on the
 * date-anchored milestones and document dates in its (public) data room, and
 * produces a traffic-light status with an investor-facing rationale and a
 * team-facing fix note.
 *
 * @param extractions - Extracted documents (with milestones + document dates)
 * @param files - The data-room files the extractions came from. Their upload
 *   timestamps anchor documents that carry no date of their own.
 * @param options.assessmentDate - The "today" reference (ISO YYYY-MM-DD).
 *   Defaults to the current date. Injected so lateness is judged relative to it.
 * @returns The schedule status, or null if there is no relevant content.
 */
export async function assessScheduleStatus(
  extractions: Map<string, ExtractedDocument>,
  files: DataRoomFile[],
  options: { assessmentDate?: string } = {},
): Promise<ScheduleStatus | null> {
  const { text, milestoneCount, latestUploadDate } =
    formatMilestonesForScheduleAssessment(
      extractions,
      buildUploadDateMap(files),
    )

  if (!text) {
    console.log("Schedule assessment skipped - no relevant documents")
    return null
  }

  const assessmentDate =
    options.assessmentDate ?? new Date().toISOString().slice(0, 10)

  console.log(
    `Assessing schedule status (${milestoneCount} milestone(s), latest upload ${latestUploadDate ?? "unknown"}, as of ${assessmentDate})...`,
  )

  const prompt = `${SCHEDULE_STATUS_PROMPT}

## Assessment Date (treat as "today")

${assessmentDate}

## Data Room — Documents & Milestones (oldest to newest by timeline anchor)

Newer documents supersede older ones when they describe the same milestone.
${
  latestUploadDate
    ? `\nMost recent upload to the data room among these documents: ${latestUploadDate}.\n`
    : ""
}
<data_room>
${text}
</data_room>`

  const { output } = await generateText({
    model: anthropic(REASONING_MODEL),
    temperature: TEMPERATURE.scheduleStatus,
    prompt,
    output: Output.object({ schema: scheduleStatusSchema }),
  })

  console.log(
    `Schedule assessment complete: ${output.traffic_light} (confidence: ${output.confidence})`,
  )

  return output
}
