import { TEST_PROJECTS } from "../lib/config.js"
import {
  assessScheduleStatus,
  calculateWeightedScore,
  extractMultipleDocuments,
  fillOutQuestionnaire,
  formatExtractedDocumentsAsText,
  generateTodos,
  getTrlAnalysis,
  type ScheduleStatus,
  TRAFFIC_LIGHT_LABELS,
} from "../lib/llm.js"
import { getLocalInputFiles } from "../lib/local-files.js"
import {
  getAllProjects,
  getDataRoomHash,
  getProjectDataRoom,
  getPublicExtractableFiles,
} from "../lib/molecule.js"
import {
  dataroomHashChanged,
  getClosedTodos,
  updateScheduleStatus,
  updateTrlAndScoringAsDraft,
} from "../lib/sanity.js"

const scheduleOnly = process.env.SCHEDULE_ONLY === "true"

interface Project {
  oclId: string
  name: string
}

function logScoringResults(
  name: string,
  oclId: string,
  scoringResult: NonNullable<
    Awaited<ReturnType<typeof calculateWeightedScore>>
  >,
): void {
  console.log("\n========== SCORING RESULTS ==========")
  console.log(`Project: ${name} (${oclId})`)
  console.log(`TRL Level: ${scoringResult.trlLevel}`)
  console.log("\nCriterion Scores:")

  const criterionScores = scoringResult.scoring.criterion_scores
  for (const [criterion, data] of Object.entries(criterionScores)) {
    const score = data as {
      score: number
      weight: number
      weighted_score: number
      rationale: string
    }
    console.log(`\n  ${criterion.replace(/_/g, " ").toUpperCase()}:`)
    console.log(`    Score: ${score.score}/5`)
    console.log(`    Weight: ${(score.weight * 100).toFixed(0)}%`)
    console.log(`    Weighted Score: ${score.weighted_score.toFixed(2)}`)
    console.log(`    Rationale: ${score.rationale}`)
  }

  console.log(
    `\nFinal Weighted Score: ${scoringResult.scoring.final_weighted_score.toFixed(2)}`,
  )
  console.log(`\nInterpretation: ${scoringResult.scoring.score_interpretation}`)
  console.log("=====================================\n")
}

function logScheduleStatus(
  name: string,
  oclId: string,
  scheduleStatus: ScheduleStatus,
): void {
  console.log("\n========== PROJECT VITALS ==========")
  console.log(`Project: ${name} (${oclId})`)
  console.log(
    `Status: ${TRAFFIC_LIGHT_LABELS[scheduleStatus.traffic_light]} (${scheduleStatus.traffic_light})`,
  )
  console.log(`Confidence: ${scheduleStatus.confidence}`)
  console.log(`Report: ${scheduleStatus.report}`)
  console.log("\n--- AI Analysis Page ---")
  console.log(`Rationale (investors): ${scheduleStatus.rationale}`)
  console.log(`\nFix (team): ${scheduleStatus.fix}`)
  if (scheduleStatus.signals.length > 0) {
    console.log(`\nSignals (${scheduleStatus.signals.length}):`)
    for (const s of scheduleStatus.signals) {
      const ref = s.reference_date ? ` [${s.reference_date}]` : ""
      const src = s.source_document ? ` (${s.source_document})` : ""
      console.log(`  • (${s.impact})${ref} ${s.observation}${src}`)
    }
  }
  console.log("=====================================\n")
}

async function processProject(project: Project): Promise<void> {
  const { oclId, name } = project

  console.log("--------------------------------")
  console.log(`Processing Project: ${name} (OCL ID: ${oclId})`)

  // Additional files placed manually in input/files/<oclId>/ are processed
  // alongside the files fetched from the Molecule API.
  const localInputFiles = await getLocalInputFiles(oclId)

  const { shortname, files } = await getProjectDataRoom(oclId)
  const currentHash = await getDataRoomHash(files, localInputFiles)
  const forceProcess = process.env.FORCE_PROCESS === "true"

  // The schedule status depends on today's date, not just the data room, so
  // status-only runs never skip on an unchanged hash.
  if (
    !scheduleOnly &&
    !forceProcess &&
    !(await dataroomHashChanged(oclId, currentHash))
  ) {
    console.log(
      `Skipping ${oclId} - dataroom hash unchanged (set FORCE_PROCESS=true to override)`,
    )
    return
  }

  const extractableFiles = [
    ...getPublicExtractableFiles(files),
    ...localInputFiles,
  ]

  if (extractableFiles.length === 0) {
    console.log(`Skipping ${oclId} - no extractable public files in dataroom`)
    return
  }

  if (localInputFiles.length > 0) {
    console.log(
      `Including ${localInputFiles.length} local input file(s) from input/files/${oclId}/`,
    )
  }

  console.log(`Found ${extractableFiles.length} extractable file(s) to process`)

  const { extractions, complete } = await extractMultipleDocuments(
    oclId,
    extractableFiles,
  )
  const formattedContent = formatExtractedDocumentsAsText(
    extractions,
    extractableFiles,
  )

  if (scheduleOnly) {
    const scheduleStatus = await assessScheduleStatus(
      extractions,
      extractableFiles,
    )
    if (!scheduleStatus) return
    logScheduleStatus(name, oclId, scheduleStatus)
    await updateScheduleStatus(oclId, scheduleStatus)
    return
  }

  if (!complete) {
    console.log(
      `Extraction incomplete for ${oclId} - proceeding with best-effort content but NOT committing dataroom hash (will retry next run)`,
    )
  }

  if (!formattedContent) {
    console.log(`Skipping ${oclId} - no relevant content found`)
    return
  }

  // Step 1: Fill out questionnaire and get TRL analysis
  const questionnaireText = await fillOutQuestionnaire(formattedContent)
  const trlAnalysis = await getTrlAnalysis(questionnaireText)

  console.log(`TRL Classification: ${trlAnalysis.trl_classification}`)

  // Step 2: Calculate weighted score using the TRL we just determined
  // Only calculates for TRL 1, 2, 3 - returns null for other levels
  const scoringResult = await calculateWeightedScore(
    trlAnalysis.trl_classification,
    formattedContent,
  )

  if (scoringResult) {
    logScoringResults(name, oclId, scoringResult)
  }

  // Step 3: Generate todos based on scoring results and data room content
  let todos = null
  if (scoringResult) {
    const closedTodos = await getClosedTodos(oclId)
    if (closedTodos.length > 0) {
      console.log(
        `Found ${closedTodos.length} closed todo(s) - excluding them from generation`,
      )
    }

    todos = await generateTodos(
      trlAnalysis.trl_classification,
      scoringResult,
      formattedContent,
      closedTodos,
    )

    if (todos && todos.length > 0) {
      console.log("\n========== GENERATED TODOS ==========")
      console.log(`Project: ${name} (${oclId})`)
      console.log(`TRL Level: ${trlAnalysis.trl_classification}`)
      console.log(`\nTodos (${todos.length}):`)

      const publicTodos = todos.filter((t) => t.type === "public")
      const privateTodos = todos.filter((t) => t.type === "private")

      if (publicTodos.length > 0) {
        console.log(`\n  --- Public Todos (${publicTodos.length}) ---`)
        for (const todo of publicTodos) {
          console.log(`\n  [${todo.criterion_key}] ${todo.title}`)
          console.log(`    Type: ${todo.type}`)
          console.log(`    Effort: ${todo.effort}`)
          console.log(`    Description: ${todo.description}`)
          console.log(`    Specificity: ${todo.specificity}`)
        }
      }

      if (privateTodos.length > 0) {
        console.log(`\n  --- Private Todos (${privateTodos.length}) ---`)
        for (const todo of privateTodos) {
          console.log(`\n  [${todo.criterion_key}] ${todo.title}`)
          console.log(`    Type: ${todo.type}`)
          console.log(`    Effort: ${todo.effort}`)
          console.log(`    Description: ${todo.description}`)
          console.log(`    Specificity: ${todo.specificity}`)
        }
      }

      console.log("\n=====================================")
    }
  }

  // Step 4: Assess schedule status (traffic light) from milestone dates,
  // document dates, and — for documents that state no date — upload dates.
  const scheduleStatus = await assessScheduleStatus(
    extractions,
    extractableFiles,
  )

  if (scheduleStatus) {
    logScheduleStatus(name, oclId, scheduleStatus)
  }

  // Step 5: Update Sanity with TRL data, scoring results, and todos
  await updateTrlAndScoringAsDraft(
    oclId,
    name,
    shortname,
    trlAnalysis,
    currentHash,
    scoringResult,
    todos,
    scheduleStatus,
    complete,
  )

  console.log(`Completed: ${name} - TRL: ${trlAnalysis.trl_classification}`)
}

/**
 * Main entry point for local development.
 * Processes a single project when OCL_ID is set, otherwise processes test
 * projects or all projects based on USE_ALL_PROJECTS env var.
 */
async function main(): Promise<void> {
  const singleOclId = process.env.OCL_ID?.trim()
  const useAllProjects = process.env.USE_ALL_PROJECTS === "true"

  let projects: Project[]

  if (singleOclId) {
    const oclId = singleOclId.toLowerCase()
    console.log(`Processing single project (OCL_ID=${oclId})...`)
    projects = [{ oclId, name: oclId }]
  } else if (useAllProjects) {
    console.log("Fetching all projects from GraphQL...")
    const fetchedProjects = await getAllProjects()
    projects = fetchedProjects.map((p) => ({
      oclId: p.oclId,
      name: p.name,
    }))
  } else {
    console.log("Using test projects (set USE_ALL_PROJECTS=true for all)...")
    projects = TEST_PROJECTS.map((oclId) => ({ oclId, name: oclId }))
  }

  console.log(`Processing ${projects.length} project(s)...\n`)

  for (const [index, project] of projects.entries()) {
    console.log(`\nProcessing project ${index + 1} of ${projects.length}`)
    try {
      await processProject(project)
    } catch (error) {
      console.error(`Error processing ${project.name}:`, error)
    }
  }

  console.log("\n================================")
  console.log("All projects processed")
}

main().catch((error) => {
  console.error("Fatal error:", error)
  process.exit(1)
})
