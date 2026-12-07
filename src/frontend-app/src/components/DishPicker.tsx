import { useState, type DragEvent } from 'react';
import { imageFiles } from '../format';
import { useObjectUrl } from '../useObjectUrl';

interface Props {
  file: File | null;
  onChange: (file: File | null) => void;
}

/** One large drop zone; once a photo is picked it fills the zone with a small clear button. */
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
    <div className="field" onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop}>
      <div className="field__head">
        <h2 className="field__label">Your dish</h2>
      </div>
      {file ? (
        <div className="zone zone--filled">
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
        <label className={over ? 'drop zone drop--over' : 'drop zone'}>
          <span className="drop__plus" aria-hidden="true">
            +
          </span>
          <span className="drop__title">Add a photo</span>
          <span className="drop__text">Tap to take one, or drop it here</span>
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
    </div>
  );
}
