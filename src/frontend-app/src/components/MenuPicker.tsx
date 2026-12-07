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
    <div className="tile">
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

/** Thumbnails in a three-column grid plus an "add" tile that goes away once the grid is full. */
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
    if (room > 0) setOver(true);
  };
  const onDragLeave = () => setOver(false);
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    add(e.dataTransfer.files);
  };

  // The add tile fills the row while there is nothing to show, then shrinks to one cell.
  const addClass = [
    'drop',
    'tile--add',
    files.length === 0 ? 'tile--wide' : '',
    over ? 'drop--over' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div className="field" onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop}>
      <div className="field__head">
        <h2 className="field__label">Menu photos</h2>
        <span className="field__hint">
          {files.length} of {max}
        </span>
      </div>
      <div className="tiles">
        {files.map((f, i) => (
          <Thumb
            key={`${f.name}-${f.size}-${f.lastModified}-${i}`}
            file={f}
            index={i}
            onRemove={() => remove(i)}
          />
        ))}
        {room > 0 && (
          <label className={addClass}>
            <span className="drop__plus" aria-hidden="true">
              +
            </span>
            {files.length === 0 ? (
              <>
                <span className="drop__title">Add menu photos</span>
                <span className="drop__text">Tap to choose, or drop them here</span>
              </>
            ) : (
              <span className="drop__text">Add</span>
            )}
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
        )}
      </div>
    </div>
  );
}
