import { useState, type DragEvent } from 'react';
import { imageFiles } from '../format';
import { useObjectUrl } from '../useObjectUrl';

interface Props {
  file: File | null;
  onChange: (file: File | null) => void;
}

export default function DishPicker({ file, onChange }: Props) {
  const [over, setOver] = useState(false);
  const url = useObjectUrl(file);

  const onDragOver = (e: DragEvent) => {
    e.preventDefault();
    setOver(true);
  };
  const onDragLeave = () => setOver(false);
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const [first] = imageFiles(e.dataTransfer.files);
    if (first) onChange(first);
  };

  return (
    <section
      className="card"
      aria-label="Your dish"
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <h2 className="card__title">Your dish</h2>
      {file ? (
        <div className="preview">
          <img src={url ?? undefined} alt="Your dish photo" />
          <button
            type="button"
            className="x-btn"
            aria-label="Remove dish photo"
            onClick={() => onChange(null)}
          >
            <span aria-hidden="true">×</span>
          </button>
        </div>
      ) : (
        <label className={over ? 'drop drop--over' : 'drop'}>
          <span className="drop__plus" aria-hidden="true">
            +
          </span>
          <span className="drop__title">Add a photo</span>
          <span>Tap to take one, or drop it here</span>
          <input
            className="visually-hidden"
            type="file"
            accept="image/*"
            capture="environment"
            aria-label="Dish photo"
            onChange={(e) => {
              const [first] = imageFiles(e.target.files);
              if (first) onChange(first);
              e.target.value = '';
            }}
          />
        </label>
      )}
    </section>
  );
}
