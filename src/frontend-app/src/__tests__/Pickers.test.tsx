import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import DishPicker from '../components/DishPicker';
import MenuPicker from '../components/MenuPicker';

const png = (name: string) =>
  new File([new Uint8Array([137, 80, 78, 71])], name, { type: 'image/png' });
const txt = (name: string) => new File(['hello'], name, { type: 'text/plain' });

/** A drop event carrying files, as the browser builds it. */
function drop(target: Element, files: File[]) {
  fireEvent.dragOver(target, { dataTransfer: { files } });
  fireEvent.drop(target, { dataTransfer: { files } });
}

describe('DishPicker', () => {
  it('shows the empty drop zone and reports the first picked image', () => {
    const onChange = vi.fn();
    render(<DishPicker file={null} onChange={onChange} />);
    expect(screen.getByText('Add a photo')).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Dish photo'), {
      target: { files: [png('dish.png'), png('second.png')] },
    });
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange.mock.calls[0][0].name).toBe('dish.png');
  });

  it('ignores a file that is not an image', () => {
    const onChange = vi.fn();
    render(<DishPicker file={null} onChange={onChange} />);
    fireEvent.change(screen.getByLabelText('Dish photo'), { target: { files: [txt('a.txt')] } });
    expect(onChange).not.toHaveBeenCalled();
  });

  it('accepts a dropped photo and highlights the zone while dragging', () => {
    const onChange = vi.fn();
    const { container } = render(<DishPicker file={null} onChange={onChange} />);
    const field = container.querySelector('.field')!;
    fireEvent.dragOver(field, { dataTransfer: { files: [] } });
    expect(container.querySelector('.drop--over')).toBeTruthy();
    fireEvent.dragLeave(field);
    expect(container.querySelector('.drop--over')).toBeNull();
    drop(field, [png('dropped.png')]);
    expect(onChange.mock.calls[0][0].name).toBe('dropped.png');
  });

  it('shows the picked photo with a remove button', () => {
    const onChange = vi.fn();
    render(<DishPicker file={png('dish.png')} onChange={onChange} />);
    expect(screen.getByAltText('Your dish photo')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Remove dish photo' }));
    expect(onChange).toHaveBeenCalledWith(null);
  });
});

describe('MenuPicker', () => {
  it('adds several photos at once and counts them', () => {
    const onChange = vi.fn();
    render(<MenuPicker files={[]} onChange={onChange} />);
    expect(screen.getByText('0 of 5')).toBeTruthy();
    expect(screen.getByText('Add menu photos')).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Menu photos'), {
      target: { files: [png('m1.png'), txt('notes.txt'), png('m2.png')] },
    });
    expect(onChange.mock.calls[0][0].map((f: File) => f.name)).toEqual(['m1.png', 'm2.png']);
  });

  it('never goes past the maximum', () => {
    const onChange = vi.fn();
    render(<MenuPicker files={[png('m1.png')]} onChange={onChange} max={2} />);
    expect(screen.getByText('1 of 2')).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Menu photos'), {
      target: { files: [png('m2.png'), png('m3.png')] },
    });
    expect(onChange.mock.calls[0][0]).toHaveLength(2);
  });

  it('hides the add tile once full and removes one photo by index', () => {
    const onChange = vi.fn();
    const files = [png('a.png'), png('b.png')];
    render(<MenuPicker files={files} onChange={onChange} max={2} />);
    expect(screen.queryByLabelText('Menu photos')).toBeNull();
    expect(screen.getAllByAltText(/Menu photo \d/)).toHaveLength(2);
    fireEvent.click(screen.getByRole('button', { name: 'Remove menu photo 1' }));
    expect(onChange.mock.calls[0][0].map((f: File) => f.name)).toEqual(['b.png']);
  });

  it('accepts dropped photos, and ignores drag highlighting when full', () => {
    const onChange = vi.fn();
    const { container, rerender } = render(<MenuPicker files={[]} onChange={onChange} />);
    const field = container.querySelector('.field')!;
    drop(field, [png('dropped.png')]);
    expect(onChange.mock.calls[0][0][0].name).toBe('dropped.png');

    rerender(<MenuPicker files={[png('a.png')]} onChange={onChange} max={1} />);
    fireEvent.dragOver(container.querySelector('.field')!, { dataTransfer: { files: [] } });
    expect(container.querySelector('.drop--over')).toBeNull();
    fireEvent.dragLeave(container.querySelector('.field')!);
  });
});
