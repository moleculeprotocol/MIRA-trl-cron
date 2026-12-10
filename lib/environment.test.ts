import assert from "node:assert/strict"
import { test } from "node:test"
import { MOLECULE_GRAPHQL_ENDPOINTS, SANITY_DATASETS } from "./config.js"
import { environmentFrom } from "./environment.js"

test("staging reads the staging Molecule API and writes the staging dataset", () => {
  const environment = environmentFrom("staging")
  assert.equal(
    MOLECULE_GRAPHQL_ENDPOINTS[environment],
    "https://staging.graphql.api.molecule.xyz/graphql",
  )
  assert.equal(SANITY_DATASETS[environment], "staging-dataset")
})

test("production reads the production Molecule API and writes the production dataset", () => {
  const environment = environmentFrom("production")
  assert.equal(
    MOLECULE_GRAPHQL_ENDPOINTS[environment],
    "https://production.graphql.api.molecule.xyz/graphql",
  )
  assert.equal(SANITY_DATASETS[environment], "production-dataset")
})

test("anything but production is staging", () => {
  assert.equal(environmentFrom(undefined), "staging")
  assert.equal(environmentFrom(""), "staging")
  assert.equal(environmentFrom("Production"), "staging")
})
