import { MOLECULE_GRAPHQL_ENDPOINTS, SANITY_DATASETS } from "./config.js"

export type Environment = "staging" | "production"

/** Production only when asked for by name; anything else is staging. */
export function environmentFrom(value: string | undefined): Environment {
  return value === "production" ? "production" : "staging"
}

/** One setting for both sides, so a run reads and writes the same environment. */
export const environment = environmentFrom(process.env.ENVIRONMENT)

export const moleculeGraphqlEndpoint = MOLECULE_GRAPHQL_ENDPOINTS[environment]

export const sanityDataset = SANITY_DATASETS[environment]

console.log(
  `Using ${environment} environment (Molecule API: ${moleculeGraphqlEndpoint}, Sanity dataset: ${sanityDataset})`,
)
