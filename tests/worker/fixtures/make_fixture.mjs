import { writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";

const SRC = "https://github.com/nikit34/olx-car-parser/releases/download/latest-data/models.json";
const OUT = new URL("./models.json", import.meta.url);

const r = await fetch(SRC, { headers: { "user-agent": "carsbuyer-fixture/1.0" } });
if (!r.ok) {
  console.error(`${SRC} → ${r.status}`);
  process.exit(1);
}
const doc = await r.json();
const models = Object.keys(doc.models || {});
if (!models.length) {
  console.error("the blob carries no models");
  process.exit(1);
}

writeFileSync(OUT, JSON.stringify(doc) + "\n");
console.log(`models.json: ${models.length} models, built_at ${doc.built_at}`);

execFileSync(process.execPath, [new URL("./make_intl_fixture.mjs", import.meta.url).pathname],
  { stdio: "inherit" });
