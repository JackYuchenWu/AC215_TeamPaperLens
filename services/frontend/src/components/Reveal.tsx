import { motion } from 'framer-motion';
import type { ReactNode } from 'react';

/** Fades content up as it scrolls into view, once. */
export function Reveal({ children, delay = 0, className }: { children: ReactNode; delay?: number; className?: string }) {
  return (
    <motion.div
      className={className}
      initial={{ opacity: 0, y: 28 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '-60px' }}
      transition={{ duration: 0.8, delay, ease: [0.28, 0.11, 0.32, 1] }}
    >
      {children}
    </motion.div>
  );
}
