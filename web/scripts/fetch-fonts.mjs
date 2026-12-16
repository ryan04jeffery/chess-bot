// Downloads General Sans from Fontshare into public/fonts/ if it isn't there yet.
// The font's licence (ITF FFL) allows self-hosting it on this site but not redistributing it
// through a repository, so the file is gitignored and fetched before dev and build instead.
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { inflateRawSync } from "node:zlib";

const TARGET = "public/fonts/GeneralSans-Variable.woff2";
const ENTRY = "Fonts/WEB/fonts/GeneralSans-Variable.woff2";
const URL = "https://api.fontshare.com/v2/fonts/download/general-sans";

if (existsSync(TARGET)) process.exit(0);

const res = await fetch(URL);
if (!res.ok) throw new Error(`Fontshare download failed: ${res.status}`);
const zip = Buffer.from(await res.arrayBuffer());

// Find the file in the zip's central directory and inflate it.
const eocd = zip.lastIndexOf(Buffer.from([0x50, 0x4b, 0x05, 0x06]));
const count = zip.readUInt16LE(eocd + 10);
let p = zip.readUInt32LE(eocd + 16);
for (let n = 0; n < count; n++) {
  const method = zip.readUInt16LE(p + 10);
  const size = zip.readUInt32LE(p + 20);
  const nameLen = zip.readUInt16LE(p + 28);
  const extraLen = zip.readUInt16LE(p + 30);
  const commentLen = zip.readUInt16LE(p + 32);
  const local = zip.readUInt32LE(p + 42);
  const name = zip.toString("utf8", p + 46, p + 46 + nameLen);
  if (name.endsWith(ENTRY)) {
    const start = local + 30 + zip.readUInt16LE(local + 26) + zip.readUInt16LE(local + 28);
    const data = zip.subarray(start, start + size);
    mkdirSync("public/fonts", { recursive: true });
    writeFileSync(TARGET, method === 8 ? inflateRawSync(data) : data);
    console.log(`Fetched ${TARGET}`);
    process.exit(0);
  }
  p += 46 + nameLen + extraLen + commentLen;
}
throw new Error(`${ENTRY} not found in the Fontshare download`);
