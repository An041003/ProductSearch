import React, { useMemo, useState } from 'react';
import { CheckCircle2, ExternalLink, Info, Star, X } from 'lucide-react';

const clipText = (value, max = 180) => {
  const text = String(value || '').trim();
  if (text.length <= max) return text;
  return `${text.slice(0, max).trim()}...`;
};

const imageUrl = (product, apiBaseUrl) => {
  const path = product.image_url_local || product.image_path || product.image_url;
  if (!path) return 'https://placehold.co/480x480?text=No+Image';
  if (path.startsWith('http')) return path;
  const cleanBase = apiBaseUrl.replace(/\/+$/, '');
  const cleanPath = path.replace(/^\/+/, '');
  return `${cleanBase}/${cleanPath}`;
};

const ProductGrid = ({ products, apiBaseUrl }) => {
  const [selectedProduct, setSelectedProduct] = useState(null);

  const bestScore = useMemo(() => {
    const scores = products.map((product) => Number(product.score || product.similarity_score || 0));
    return scores.length ? Math.max(...scores) : 0;
  }, [products]);

  if (!products || products.length === 0) {
    return null;
  }

  return (
    <>
      <div className="mt-6 flex items-center justify-between">
        <h2 className="text-lg font-semibold">Results</h2>
        <span className="text-sm text-zinc-500">{products.length} products</span>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {products.map((product) => {
          const score = Number(product.score || product.similarity_score || 0);
          const scoreWidth = bestScore ? Math.max(8, (score / bestScore) * 100) : 0;
          const evidence = product.evidence || [];
          return (
            <article
              key={product.product_id}
              className="flex min-h-[520px] flex-col overflow-hidden rounded-md border border-zinc-200 bg-white shadow-sm"
            >
              <div className="relative aspect-square bg-zinc-100">
                <img
                  src={imageUrl(product, apiBaseUrl)}
                  alt={product.title}
                  className="h-full w-full object-cover"
                  onError={(event) => {
                    event.currentTarget.src = 'https://placehold.co/480x480?text=Image+Error';
                  }}
                />
                <div className="absolute left-2 top-2 rounded-md bg-white/90 px-2 py-1 text-xs font-semibold text-zinc-900 shadow-sm">
                  #{product.rank || '-'}
                </div>
              </div>

              <div className="flex flex-1 flex-col p-4">
                <div className="mb-2 flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <p className="text-xs font-medium uppercase text-zinc-500">{product.brand || 'Unknown brand'}</p>
                    <h3 className="mt-1 line-clamp-2 min-h-[3.25rem] text-base font-semibold leading-snug">
                      {product.title}
                    </h3>
                  </div>
                  <div className="shrink-0 rounded-md border border-zinc-200 px-2 py-1 text-sm font-semibold">
                    {product.price_display || 'N/A'}
                  </div>
                </div>

                <div className="mb-3 flex flex-wrap items-center gap-2 text-sm text-zinc-600">
                  <span className="inline-flex items-center gap-1">
                    <Star size={14} className="text-amber-500" fill="currentColor" />
                    {product.average_rating ?? 'N/A'}
                  </span>
                  <span>{product.rating_number ?? 0} reviews</span>
                  <span>{product.main_category || 'All Beauty'}</span>
                </div>

                <div className="mb-3">
                  <div className="mb-1 flex items-center justify-between text-xs text-zinc-500">
                    <span>Final score</span>
                    <span>{score.toFixed(3)}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-zinc-100">
                    <div className="h-full rounded-full bg-zinc-950" style={{ width: `${scoreWidth}%` }} />
                  </div>
                </div>

                <p className="mb-3 min-h-[3.5rem] text-sm leading-6 text-zinc-600">
                  {clipText(product.description || product.features, 150) || 'No description available.'}
                </p>

                <div className="mb-4 space-y-1">
                  {(product.match_reasons || []).slice(0, 3).map((reason) => (
                    <div key={reason} className="flex items-start gap-2 text-sm text-zinc-700">
                      <CheckCircle2 size={15} className="mt-0.5 shrink-0 text-emerald-600" />
                      <span>{reason}</span>
                    </div>
                  ))}
                </div>

                <div className="mt-auto border-t border-zinc-100 pt-3">
                  <div className="mb-3 text-xs font-semibold uppercase text-zinc-500">
                    Evidence {evidence.length ? `(${evidence.length})` : ''}
                  </div>
                  <div className="space-y-2">
                    {evidence.slice(0, 2).map((chunk) => (
                      <div key={chunk.chunk_id} className="rounded-md bg-zinc-50 p-2 text-xs leading-5 text-zinc-700">
                        <span className="font-semibold">{chunk.chunk_type}: </span>
                        {clipText(chunk.text, 150)}
                      </div>
                    ))}
                    {evidence.length === 0 && <p className="text-sm text-zinc-500">No evidence chunk selected.</p>}
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedProduct(product)}
                    className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-md border border-zinc-300 px-3 py-2 text-sm font-medium hover:bg-zinc-100"
                  >
                    <Info size={16} />
                    Details
                  </button>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {selectedProduct && (
        <div className="fixed inset-0 z-50 grid place-items-center bg-zinc-950/45 p-4">
          <div className="max-h-[90vh] w-full max-w-3xl overflow-auto rounded-md bg-white shadow-xl">
            <div className="sticky top-0 flex items-center justify-between border-b border-zinc-200 bg-white px-5 py-4">
              <h3 className="text-lg font-semibold">Product detail</h3>
              <button
                type="button"
                onClick={() => setSelectedProduct(null)}
                className="inline-flex h-9 w-9 items-center justify-center rounded-md hover:bg-zinc-100"
                aria-label="Close detail"
              >
                <X size={18} />
              </button>
            </div>
            <div className="grid gap-5 p-5 md:grid-cols-[220px_minmax(0,1fr)]">
              <img
                src={imageUrl(selectedProduct, apiBaseUrl)}
                alt={selectedProduct.title}
                className="aspect-square w-full rounded-md border border-zinc-200 object-cover"
              />
              <div>
                <p className="text-sm font-medium uppercase text-zinc-500">{selectedProduct.brand || 'Unknown brand'}</p>
                <h4 className="mt-1 text-xl font-semibold">{selectedProduct.title}</h4>
                <div className="mt-3 grid grid-cols-2 gap-2 text-sm">
                  <div className="rounded-md bg-zinc-50 p-3">
                    <span className="block text-zinc-500">Price</span>
                    <strong>{selectedProduct.price_display || 'N/A'}</strong>
                  </div>
                  <div className="rounded-md bg-zinc-50 p-3">
                    <span className="block text-zinc-500">Rating</span>
                    <strong>{selectedProduct.average_rating ?? 'N/A'}</strong>
                  </div>
                  <div className="rounded-md bg-zinc-50 p-3">
                    <span className="block text-zinc-500">Reviews</span>
                    <strong>{selectedProduct.rating_number ?? 0}</strong>
                  </div>
                  <div className="rounded-md bg-zinc-50 p-3">
                    <span className="block text-zinc-500">Score</span>
                    <strong>{Number(selectedProduct.score || 0).toFixed(3)}</strong>
                  </div>
                </div>
                {selectedProduct.image_url && (
                  <a
                    href={selectedProduct.image_url}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-3 inline-flex items-center gap-2 text-sm font-medium text-zinc-950 underline"
                  >
                    Source image
                    <ExternalLink size={14} />
                  </a>
                )}
              </div>
            </div>

            <div className="space-y-5 border-t border-zinc-200 p-5">
              <section>
                <h5 className="mb-2 font-semibold">Description</h5>
                <p className="text-sm leading-6 text-zinc-700">{selectedProduct.description || 'Unavailable.'}</p>
              </section>
              <section>
                <h5 className="mb-2 font-semibold">Features</h5>
                <p className="text-sm leading-6 text-zinc-700">{selectedProduct.features || 'Unavailable.'}</p>
              </section>
              <section>
                <h5 className="mb-2 font-semibold">Evidence chunks</h5>
                <div className="space-y-2">
                  {(selectedProduct.evidence || []).map((chunk) => (
                    <div key={chunk.chunk_id} className="rounded-md border border-zinc-200 p-3">
                      <div className="mb-1 text-xs font-semibold uppercase text-zinc-500">
                        {chunk.chunk_type} - {chunk.chunk_id}
                      </div>
                      <p className="text-sm leading-6 text-zinc-700">{chunk.text}</p>
                    </div>
                  ))}
                </div>
              </section>
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export default ProductGrid;
