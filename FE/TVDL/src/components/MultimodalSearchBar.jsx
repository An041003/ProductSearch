import React, { useRef, useState } from 'react';
import { Camera, Search, X } from 'lucide-react';

const MultimodalSearchBar = ({ onSearch, disabled = false }) => {
  const [text, setText] = useState('');
  const [preview, setPreview] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (preview) URL.revokeObjectURL(preview);
    setSelectedFile(file);
    setPreview(URL.createObjectURL(file));
  };

  const handleRemoveImage = () => {
    if (preview) URL.revokeObjectURL(preview);
    setSelectedFile(null);
    setPreview(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleSubmit = (event) => {
    event.preventDefault();
    if (disabled || (!text.trim() && !selectedFile)) return;
    onSearch({ text: text.trim(), file: selectedFile });
  };

  return (
    <form
      onSubmit={handleSubmit}
      className="rounded-md border border-zinc-200 bg-white p-3 shadow-sm focus-within:border-zinc-950"
    >
      {preview && (
        <div className="mb-3 flex items-center gap-3">
          <div className="relative h-20 w-20 overflow-hidden rounded-md border border-zinc-200 bg-zinc-100">
            <img src={preview} alt="Selected product reference" className="h-full w-full object-cover" />
          </div>
          <button
            type="button"
            onClick={handleRemoveImage}
            className="inline-flex h-9 w-9 items-center justify-center rounded-md border border-zinc-300 hover:bg-zinc-100"
            aria-label="Remove selected image"
          >
            <X size={17} />
          </button>
        </div>
      )}

      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={disabled}
          className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-md border border-zinc-300 text-zinc-700 hover:bg-zinc-100 disabled:opacity-50"
          aria-label="Upload image"
          title="Upload image"
        >
          <Camera size={20} />
        </button>

        <input ref={fileInputRef} type="file" accept="image/*" onChange={handleFileChange} className="hidden" />

        <input
          type="text"
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Find a highly rated hydrating product under 20 dollars"
          disabled={disabled}
          className="min-w-0 flex-1 rounded-md border border-zinc-300 px-3 py-2.5 outline-none focus:border-zinc-950 disabled:bg-zinc-100"
        />

        <button
          type="submit"
          disabled={disabled || (!text.trim() && !selectedFile)}
          className="inline-flex h-11 shrink-0 items-center gap-2 rounded-md bg-zinc-950 px-4 font-medium text-white hover:bg-zinc-800 disabled:cursor-not-allowed disabled:bg-zinc-300"
        >
          <Search size={18} />
          <span className="hidden sm:inline">Search</span>
        </button>
      </div>
    </form>
  );
};

export default MultimodalSearchBar;
