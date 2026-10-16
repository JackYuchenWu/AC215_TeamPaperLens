import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { ArrowUp, Search } from './Icons';

interface Props {
  initial?: string;
  onSubmit: (query: string) => void;
  disabled?: boolean;
  compact?: boolean;
  autoFocus?: boolean;
}

const MAX = 20000;

/** One field for DOI, title or pasted abstract. Enter submits; Shift+Enter adds a line. */
export function SearchBox({ initial = '', onSubmit, disabled, compact, autoFocus }: Props) {
  const [value, setValue] = useState(initial);
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => setValue(initial), [initial]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [value]);

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const q = value.trim();
    if (q && !disabled) onSubmit(q);
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <form className={`search${compact ? ' compact' : ''}`} onSubmit={submit} role="search">
      <div className="search-field">
        <Search className="search-icon" />
        <label htmlFor={compact ? 'q-compact' : 'q'} className="sr-only">
          Search by DOI, title or abstract
        </label>
        <textarea
          id={compact ? 'q-compact' : 'q'}
          ref={ref}
          rows={1}
          value={value}
          maxLength={MAX}
          autoFocus={autoFocus}
          placeholder={compact ? 'DOI, title, or abstract' : 'Paste a DOI, a paper title, or an abstract'}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={onKey}
          spellCheck={false}
        />
        <button className="search-submit" type="submit" disabled={disabled || !value.trim()} aria-label="Search">
          <ArrowUp />
        </button>
      </div>
    </form>
  );
}
