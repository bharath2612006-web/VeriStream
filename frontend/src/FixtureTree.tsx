import React, { useEffect, useMemo, useState } from "react";
import { Proof } from "./Proof";
import fixture from "./fixture-manifest.json";
type Tree = string[][];
function hex(buffer: ArrayBuffer) {
  return Array.from(new Uint8Array(buffer), (v) =>
    v.toString(16).padStart(2, "0"),
  ).join("");
}
function bytes(hex: string) {
  return Uint8Array.from(hex.match(/../g) || [], (v) => parseInt(v, 16));
}
const sha = async (data: Uint8Array<ArrayBuffer>) =>
  hex(await crypto.subtle.digest("SHA-256", data));
let cached: Promise<Tree> | undefined;
function tree() {
  return (cached ??= (async () => {
    const rows: Tree = [
      await Promise.all(
        Array.from({ length: 301 }, (_, i) =>
          sha(
            new TextEncoder().encode(
              String.fromCharCode(0) + "VeriStream synthetic frame " + i,
            ),
          ),
        ),
      ),
    ];
    while (rows.at(-1)!.length > 1) {
      const row = rows.at(-1)!;
      rows.push(
        await Promise.all(
          Array.from({ length: Math.ceil(row.length / 2) }, (_, i) =>
            sha(bytes("01" + row[2 * i] + (row[2 * i + 1] || row[2 * i]))),
          ),
        ),
      );
    }
    return rows;
  })());
}
export function FixtureTree({
  frame,
  setFrame,
}: {
  frame: number;
  setFrame: (v: number) => void;
}) {
  const [rows, load] = useState<Tree>(),
    [verified, status] = useState("Checking signature…");
  useEffect(() => {
    let live = true;
    async function check() {
      const levels = await tree();
      if (live) load(levels);
      const key = await crypto.subtle.importKey(
        "raw",
        bytes(fixture.public_key),
        "Ed25519",
        false,
        ["verify"],
      );
      const signed = await crypto.subtle.verify(
        "Ed25519",
        key,
        bytes(fixture.signature),
        new TextEncoder().encode(fixture.message),
      );
      const ok =
        signed && JSON.parse(fixture.message).merkle_root === levels.at(-1)![0];
      if (live)
        status(ok ? "Fixture signature verified" : "Fixture signature invalid");
    }
    check().catch(() => {
      if (live) status("Signature check unavailable in this browser");
    });
    return () => {
      live = false;
    };
  }, []);
  const path = useMemo(() => {
    let index = frame;
    return rows?.slice(0, -1).map((row) => {
      const proof = {
        side: index % 2 ? "left" : "right",
        hash: row[Math.min(index ^ 1, row.length - 1)],
      };
      index = Math.floor(index / 2);
      return proof;
    });
  }, [rows, frame]);
  const first = Math.min(293, Math.max(0, frame - 3));
  return (
    <details className="frame-tree">
      <summary>Frame Merkle tree · {verified}</summary>
      <p>
        Explore the signed synthetic frame identifiers. Select a leaf to move
        the frame inspector.
      </p>
      <div className="leaves">
        {Array.from({ length: 8 }, (_, i) => (
          <button
            key={i}
            aria-pressed={frame === first + i}
            onClick={() => setFrame(first + i)}
          >
            {String(first + i).padStart(3, "0")}
          </button>
        ))}
      </div>
      {rows && path && (
        <Proof leaf={rows[0][frame]} path={path} root={rows.at(-1)![0]} />
      )}
    </details>
  );
}
