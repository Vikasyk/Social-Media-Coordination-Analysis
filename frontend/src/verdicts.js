// Mirrors echo/scoring/fusion.py classify(), so threshold changes re-label clusters instantly.
export const CIB = "CIB - escalate";
export const GRASS = "Grassroots movement";
export const ORGANIC = "Organic activity";
export const SPAM = "Isolated fakes / spam";
export const REVIEW = "Needs human review";

export function classify(C, A, tc, ta, band) {
  if (C < tc - band) return A >= ta ? ORGANIC : SPAM;
  if (Math.abs(C - tc) < band || Math.abs(A - ta) < band) return REVIEW;
  return A >= ta ? GRASS : CIB;
}

export const TONE = {
  [CIB]: "cib",
  [GRASS]: "grass",
  [ORGANIC]: "organic",
  [SPAM]: "spam",
  [REVIEW]: "review",
};

export const LABEL = {
  [CIB]: "CIB, escalate",
  [GRASS]: "Grassroots movement",
  [ORGANIC]: "Organic activity",
  [SPAM]: "Isolated fakes",
  [REVIEW]: "Needs review",
};

export const MEANING = {
  [CIB]: "Coordinated group of inauthentic accounts. Send to a reviewer with the evidence below.",
  [GRASS]: "Real people coordinating around an issue. No action needed.",
  [ORGANIC]: "Ordinary, independent posting.",
  [SPAM]: "Fake-looking accounts that are not acting as a group. Send to bot review.",
  [REVIEW]: "Too close to a threshold to call. A reviewer decides.",
};
