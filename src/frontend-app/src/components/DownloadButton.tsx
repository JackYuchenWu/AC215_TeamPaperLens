import { useState } from 'react';
import { ApiError, downloadPdf } from '../api/client';
import type { Download } from '../api/types';
import { pdfName } from '../lib/format';
import { Download as DownloadIcon, Spinner } from './Icons';
import { useToast } from './Toast';

/** Enabled only when download.available. 409/502/504 fall back to Read paper. */
export function DownloadButton({ download, title, readHref, size }: { download: Download; title: string; readHref: string | null; size?: 'lg' }) {
  const [busy, setBusy] = useState(false);
  const toast = useToast();

  const onClick = async () => {
    if (!download.url) return;
    setBusy(true);
    try {
      await downloadPdf(download.url, pdfName(title));
    } catch (e) {
      const err = e instanceof ApiError ? e : null;
      const message =
        err?.code === 'pdf_unavailable'
          ? 'No downloadable PDF is available for this paper.'
          : err?.code === 'pdf_timeout'
            ? 'The PDF source took too long to respond.'
            : (err?.message ?? 'The PDF could not be downloaded.');
      toast({ message, action: readHref ? { label: 'Read paper', href: readHref } : undefined });
    } finally {
      setBusy(false);
    }
  };

  return (
    <button
      className={`btn btn-secondary${size === 'lg' ? ' btn-lg' : ''}`}
      disabled={!download.available || busy}
      onClick={onClick}
      title={download.available ? 'Download PDF' : 'No open-access PDF is known for this paper'}
    >
      {busy ? <Spinner /> : <DownloadIcon />}
      {download.available ? 'Download PDF' : 'No PDF'}
    </button>
  );
}
