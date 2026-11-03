/** 0.78 -> "78%" */
export function pct(p: number): string {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(p) ? p : 0));
  return `${Math.round(clamped * 100)}%`;
}

/** 120 + "THB" -> "120 THB"; null price -> null */
export function formatPrice(price: number | null, currency: string | null): string | null {
  if (price === null || price === undefined || !Number.isFinite(price)) return null;
  const n = new Intl.NumberFormat('en', { maximumFractionDigits: 2 }).format(price);
  return currency ? `${n} ${currency}` : n;
}

/** "th" -> "Thai" when the browser knows the code, otherwise the code itself. */
export function languageName(code: string): string {
  if (!code) return '';
  try {
    const name = new Intl.DisplayNames(['en'], { type: 'language' }).of(code);
    return name && name !== code ? name : code.toUpperCase();
  } catch {
    return code.toUpperCase();
  }
}

/** Keeps only image files from a drop or file input. */
export function imageFiles(list: FileList | File[] | null | undefined): File[] {
  if (!list) return [];
  return Array.from(list).filter((f) => f.type.startsWith('image/') || f.type === '');
}
