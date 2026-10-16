import { AnimatePresence, motion } from 'framer-motion';
import { useEffect } from 'react';
import { Close } from './Icons';
import { PaperDetail } from './PaperDetail';

/** iOS-style sheet over the results, so closing it keeps cards and scroll position. */
export function PaperSheet({ paperId, onClose }: { paperId: string | null; onClose: () => void }) {
  useEffect(() => {
    if (!paperId) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    window.addEventListener('keydown', onKey);
    return () => {
      document.body.style.overflow = prev;
      window.removeEventListener('keydown', onKey);
    };
  }, [paperId, onClose]);

  return (
    <AnimatePresence>
      {paperId && (
        <>
          <motion.div
            key="scrim"
            className="scrim"
            onClick={onClose}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.25 }}
          />
          <motion.div
            key="sheet"
            className="sheet"
            role="dialog"
            aria-modal="true"
            aria-label="Paper details"
            initial={{ y: '100%' }}
            animate={{ y: 0 }}
            exit={{ y: '100%' }}
            transition={{ type: 'spring', stiffness: 380, damping: 40, mass: 0.9 }}
            drag="y"
            dragConstraints={{ top: 0, bottom: 0 }}
            dragElastic={{ top: 0, bottom: 0.6 }}
            onDragEnd={(_, info) => (info.offset.y > 140 || info.velocity.y > 800) && onClose()}
          >
            <div className="sheet-grabber" />
            <div className="sheet-top">
              <button className="icon-btn" onClick={onClose} aria-label="Close" autoFocus>
                <Close />
              </button>
            </div>
            <div className="sheet-scroll" onPointerDownCapture={(e) => e.stopPropagation()}>
              <PaperDetail paperId={paperId} onNavigate={onClose} />
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
