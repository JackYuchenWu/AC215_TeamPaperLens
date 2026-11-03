import { useState, type DragEvent } from 'react';
import { imageFiles } from '../format';
import { useObjectUrl } from '../useObjectUrl';

interface Props {
  files: File[];
  onChange: (files: File[]) => void;
  max?: number;
}

function Thumb({ file, index, onRemove }: { file: File; index: number; onRemove: () => void }) {
  const url = useObjectUrl(file);
  return (
    <div className="thumb">
      <img src={url ?? undefined} alt={`Menu photo ${index + 1}`} />
      <button
        type="button"
        className="x-btn"
        aria-label={`Remove menu photo ${index + 1}`}
        onClick={onRemove}
      >
        <span aria-hidden="true">×</span>
      </button>
    </div>
  );
}

export default function MenuPicker({ files, onChange, max = 5 }: Props) {
  const [over, setOver] = useState(false);
  const room = Math.max(0, max - files.length);

  const add = (incoming: FileList | File[] | null) => {
    const picked = imageFiles(incoming).slice(0, room);
    if (picked.length) onChange([...files, ...picked]);
  };
  const remove = (index: number) => onChange(files.filter((_, i) => i !== index));

  const onDragOver = (e: DragEvent) => {
    e.preventDefault();
    setOver(true);
  };
  const onDragLeave = () => setOver(false);
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    add(e.dataTransfer.files);
  };

  const hint =
    files.length === 0
      ? `Up to ${max} photos`
      : room === 0
        ? `${files.length} of ${max} photos. That's the limit.`
        : `${files.length} of ${max} photos`;

  return (
    <section
      className="card"
      aria-label="Menu photos"
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <h2 className="card__title">Menu photos</h2>
      {files.length === 0 ? (
        <label className={over ? 'drop drop--over' : 'drop'}>
          <span className="drop__plus" aria-hidden="true">
            +
          </span>
          <span className="drop__title">Add menu photos</span>
          <span>Tap to choose, or drop them here</span>
          <input
            className="visually-hidden"
            type="file"
            accept="image/*"
            multiple
            aria-label="Menu photos"
            onChange={(e) => {
              add(e.target.files);
              e.target.value = '';
            }}
          />
        </label>
      ) : (
        <div className="thumbs">
          {files.map((f, i) => (
            <Thumb
              key={`${f.name}-${f.size}-${f.lastModified}-${i}`}
              file={f}
              index={i}
              onRemove={() => remove(i)}
            />
          ))}
          {room > 0 && (
            <label className={over ? 'drop drop--small drop--over' : 'drop drop--small'}>
              <span className="drop__plus" aria-hidden="true">
                +
              </span>
              <span>Add</span>
              <input
                className="visually-hidden"
                type="file"
                accept="image/*"
                multiple
                aria-label="Add menu photos"
                onChange={(e) => {
                  add(e.target.files);
                  e.target.value = '';
                }}
              />
            </label>
          )}
        </div>
      )}
      <p className="card__hint">{hint}</p>
    </section>
  );
}
