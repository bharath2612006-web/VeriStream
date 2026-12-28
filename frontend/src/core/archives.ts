// Live search over public institutions that publish their own images through open, key-free APIs.
// These images are "official source" images: they come from the institution's own server, but most
// carry no signature, so the interface never calls them signed.
export type ArchiveId = "nasa" | "loc" | "artic";

export interface ArchiveImage {
  id: string;
  archive: ArchiveId;
  title: string;
  description: string;
  credit: string;
  date: string;
  rights: string;
  thumb: string;
  full: string; // a few hundred to ~1600 px: enough to compare against
  page: string; // the institution's own record
}

export const ARCHIVES: Record<ArchiveId, { name: string; about: string; site: string }> = {
  nasa: { name: "NASA", about: "Missions, astronauts and Earth imagery", site: "https://images.nasa.gov" },
  loc: { name: "Library of Congress", about: "US news and documentary photography", site: "https://www.loc.gov/photos/" },
  artic: { name: "Art Institute of Chicago", about: "Public-domain artworks", site: "https://www.artic.edu/collection" },
};

const str = (v: unknown): string => (Array.isArray(v) ? v.map(str).filter(Boolean).join(", ") : v == null ? "" : String(v)).replace(/<[^>]*>/g, "").trim();
const https = (u: unknown) => {
  const s = str(u).replace(/^\/\//, "https://").replace(/^http:/, "https:");
  return s.startsWith("https://") ? encodeURI(decodeURI(s)) : "";
};

/** The Library lists contributors as "lange, dorothea". */
const person = (name: string) => name.split(", ").reverse().join(" ").replace(/(^|[\s-])\p{L}/gu, (c) => c.toUpperCase());

export function parseNasa(json: any): ArchiveImage[] {
  return (json?.collection?.items ?? []).flatMap((it: any) => {
    const d = it.data?.[0];
    const thumb = https(it.links?.find((l: any) => l.rel === "preview")?.href ?? it.links?.[0]?.href);
    if (!d?.nasa_id || !thumb) return [];
    const large = it.links?.filter((l: any) => l.render === "image" && l.width >= 800 && l.width <= 2000).sort((a: any, b: any) => a.width - b.width)[0]?.href;
    return [
      {
        id: `nasa:${d.nasa_id}`,
        archive: "nasa",
        title: str(d.title),
        description: str(d.description),
        credit: ["NASA", str(d.photographer || d.secondary_creator)].filter(Boolean).join(" / "),
        date: str(d.date_created).slice(0, 10),
        rights: "Generally not copyrighted; see NASA media guidelines",
        thumb,
        full: https(large) || thumb,
        page: `https://images.nasa.gov/details/${encodeURIComponent(d.nasa_id)}`,
      },
    ];
  });
}

export function parseLoc(json: any): ArchiveImage[] {
  return (json?.results ?? []).flatMap((r: any) => {
    const urls: string[] = (r.image_url ?? []).map((u: string) => https(u.split("#")[0])).filter((u: string) => /\.(jpe?g|png)$/i.test(u));
    const full = urls[urls.length - 1];
    if (!r.id || !full || full.includes("_150px")) return []; // only a tiny preview is online: nothing to compare with
    return [
      {
        id: `loc:${r.id}`,
        archive: "loc",
        title: str(r.title),
        description: str(r.description),
        credit: (r.contributor ?? []).map(person).join(", ") || "Library of Congress",
        date: str(r.date).slice(0, 10).replace(/-01-01$/, ""), // year-only records are padded to 1 January
        rights: "See the rights statement on the record",
        thumb: urls[Math.min(1, urls.length - 1)],
        full,
        page: https(r.id),
      },
    ];
  });
}

export function parseArtic(json: any): ArchiveImage[] {
  const iiif = json?.config?.iiif_url ?? "https://www.artic.edu/iiif/2";
  return (json?.data ?? []).flatMap((o: any) =>
    o.image_id && o.is_public_domain
      ? [
          {
            id: `artic:${o.id}`,
            archive: "artic",
            title: str(o.title),
            description: str(o.medium_display),
            credit: str(o.artist_title) || "Art Institute of Chicago",
            date: str(o.date_display),
            rights: "Public domain (CC0)",
            thumb: `${iiif}/${o.image_id}/full/400,/0/default.jpg`,
            full: `${iiif}/${o.image_id}/full/843,/0/default.jpg`,
            page: `https://www.artic.edu/artworks/${o.id}`,
          },
        ]
      : [],
  );
}

async function json(url: string, signal?: AbortSignal) {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`${new URL(url).host} answered ${res.status}`);
  return res.json();
}

const mentions = (r: ArchiveImage, query: string) => {
  const text = `${r.title} ${r.credit} ${r.date}`.toLowerCase();
  return query.toLowerCase().split(/\s+/).every((w) => text.includes(w));
};

export async function searchArchive(id: ArchiveId, query: string, page: number, signal?: AbortSignal): Promise<ArchiveImage[]> {
  const q = encodeURIComponent(query);
  switch (id) {
    case "nasa":
      return parseNasa(await json(`https://images-api.nasa.gov/search?q=${q}&media_type=image&page_size=24&page=${page}`, signal));
    case "loc":
      return parseLoc(await json(`https://www.loc.gov/photos/?q=${q}&fo=json&c=24&sp=${page}&fa=online-format:image&at=results`, signal));
    case "artic":
      // The museum's search always fills the page, so drop works that do not mention the query at all.
      return parseArtic(
        await json(
          `https://api.artic.edu/api/v1/artworks/search?q=${q}&limit=24&page=${page}&fields=id,title,image_id,artist_title,date_display,medium_display,is_public_domain&query[term][is_public_domain]=true`,
          signal,
        ),
      ).filter((r) => mentions(r, query));
  }
}
