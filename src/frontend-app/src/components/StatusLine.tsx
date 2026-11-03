interface Props {
  message: string | null | undefined;
  tone?: 'error' | 'muted';
}

/** One line under the button: the API's error sentence, or a quiet note. */
export default function StatusLine({ message, tone = 'error' }: Props) {
  if (!message) return null;
  return (
    <p className={`status status--${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
      {message}
    </p>
  );
}
