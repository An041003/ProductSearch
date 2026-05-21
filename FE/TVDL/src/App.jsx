import React, { useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  Bot,
  Filter,
  Image as ImageIcon,
  Search,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import MultimodalSearchBar from './components/MultimodalSearchBar';
import ProductGrid from './components/ProductGrid';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

function App() {
  const [products, setProducts] = useState([]);
  const [aiMessage, setAiMessage] = useState('');
  const [parsedQuery, setParsedQuery] = useState(null);
  const [searchStatus, setSearchStatus] = useState('');
  const [latencyMs, setLatencyMs] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [evalReport, setEvalReport] = useState(null);
  const [filters, setFilters] = useState({
    minRating: '',
    maxPrice: '',
    brand: '',
  });

  const activeFilterCount = useMemo(
    () => Object.values(filters).filter((value) => String(value).trim()).length,
    [filters],
  );

  const buildFilterPayload = () => {
    const payload = {};
    if (filters.minRating) payload.min_rating = Number(filters.minRating);
    if (filters.maxPrice) payload.price_max = Number(filters.maxPrice);
    if (filters.brand.trim()) payload.brand = filters.brand.trim();
    return payload;
  };

  const handleSearch = async ({ text, file }) => {
    setIsLoading(true);
    setProducts([]);
    setAiMessage('');
    setParsedQuery(null);
    setLatencyMs(null);
    setSearchStatus('');
    setEvalReport(null);

    try {
      let response;
      const formData = new FormData();

      if (file && text) {
        formData.append('file', file);
        formData.append('text', text);
        formData.append('k', 10);
        formData.append('weight', 0.6);
        response = await fetch(`${API_BASE_URL}/api/search/multimodal`, {
          method: 'POST',
          body: formData,
        });
      } else if (file) {
        formData.append('file', file);
        response = await fetch(`${API_BASE_URL}/api/search/image?k=10`, {
          method: 'POST',
          body: formData,
        });
      } else {
        response = await fetch(`${API_BASE_URL}/api/search/text`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query: text,
            top_k: 10,
            filters: buildFilterPayload(),
          }),
        });
      }

      if (!response.ok) {
        const detail = await response.text();
        throw new Error(detail || `HTTP ${response.status}`);
      }

      const data = await response.json();
      const resultProducts = data.results || data.products || [];
      setProducts(resultProducts);
      setAiMessage(data.ai_message || '');
      setParsedQuery(data.parsed_query || null);
      setLatencyMs(data.latency_ms ?? data.search_time_ms ?? null);
      if (resultProducts.length === 0) {
        setSearchStatus('Khong tim thay san pham phu hop.');
      }
    } catch (error) {
      console.error(error);
      setSearchStatus('Khong ket noi duoc backend hoac search bi loi.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleRecommend = async () => {
    const query = parsedQuery?.semantic_query || 'best highly rated beauty product with positive reviews';
    setIsLoading(true);
    setSearchStatus('');
    try {
      const response = await fetch(`${API_BASE_URL}/api/recommend`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: 5 }),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      setAiMessage(data.answer || '');
    } catch (error) {
      console.error(error);
      setSearchStatus('Khong tao duoc recommendation.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleEvaluation = async () => {
    setIsLoading(true);
    setSearchStatus('');
    try {
      const response = await fetch(`${API_BASE_URL}/api/evaluate/retrieval`, {
        method: 'POST',
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      setEvalReport(data.report);
    } catch (error) {
      console.error(error);
      setSearchStatus('Khong doc duoc evaluation report.');
    } finally {
      setIsLoading(false);
    }
  };

  const modes = evalReport?.modes || {};

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-950">
      <header className="border-b border-zinc-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-col gap-5 px-4 py-5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex items-center gap-3">
              <div className="grid h-10 w-10 place-items-center rounded-lg bg-zinc-950 text-white">
                <Search size={21} />
              </div>
              <div>
                <h1 className="text-2xl font-semibold tracking-normal">Modern Product RAG Search</h1>
                <p className="text-sm text-zinc-500">Amazon Reviews 2023, CLIP, FAISS, PostgreSQL</p>
              </div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-sm text-zinc-600">
            <span className="inline-flex items-center gap-1 rounded-md border border-zinc-200 px-3 py-2">
              <Activity size={16} />
              {latencyMs === null ? 'Ready' : `${latencyMs} ms`}
            </span>
            <button
              type="button"
              onClick={handleRecommend}
              className="inline-flex items-center gap-2 rounded-md bg-zinc-950 px-3 py-2 text-white hover:bg-zinc-800"
            >
              <Bot size={16} />
              Recommend
            </button>
            <button
              type="button"
              onClick={handleEvaluation}
              className="inline-flex items-center gap-2 rounded-md border border-zinc-300 px-3 py-2 hover:bg-zinc-100"
            >
              <BarChart3 size={16} />
              Evaluation
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl gap-5 px-4 py-5 lg:grid-cols-[280px_minmax(0,1fr)]">
        <aside className="h-fit border-b border-zinc-200 pb-5 lg:border-b-0 lg:border-r lg:pr-5">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold uppercase tracking-normal text-zinc-700">
              <SlidersHorizontal size={16} />
              Filters
            </h2>
            {activeFilterCount > 0 && (
              <button
                type="button"
                onClick={() => setFilters({ minRating: '', maxPrice: '', brand: '' })}
                className="text-xs text-zinc-500 hover:text-zinc-950"
              >
                Clear
              </button>
            )}
          </div>

          <div className="space-y-4">
            <label className="block text-sm">
              <span className="mb-1 block text-zinc-600">Minimum rating</span>
              <select
                value={filters.minRating}
                onChange={(event) => setFilters((current) => ({ ...current, minRating: event.target.value }))}
                className="w-full rounded-md border border-zinc-300 bg-white px-3 py-2 outline-none focus:border-zinc-950"
              >
                <option value="">Any</option>
                <option value="3.5">3.5+</option>
                <option value="4">4.0+</option>
                <option value="4.5">4.5+</option>
              </select>
            </label>

            <label className="block text-sm">
              <span className="mb-1 block text-zinc-600">Max price</span>
              <input
                type="number"
                min="0"
                value={filters.maxPrice}
                onChange={(event) => setFilters((current) => ({ ...current, maxPrice: event.target.value }))}
                placeholder="20"
                className="w-full rounded-md border border-zinc-300 px-3 py-2 outline-none focus:border-zinc-950"
              />
            </label>

            <label className="block text-sm">
              <span className="mb-1 block text-zinc-600">Brand contains</span>
              <input
                type="text"
                value={filters.brand}
                onChange={(event) => setFilters((current) => ({ ...current, brand: event.target.value }))}
                placeholder="Tooletries"
                className="w-full rounded-md border border-zinc-300 px-3 py-2 outline-none focus:border-zinc-950"
              />
            </label>
          </div>

          {parsedQuery && (
            <div className="mt-6 rounded-md border border-zinc-200 bg-white p-3">
              <div className="mb-2 flex items-center gap-2 text-sm font-semibold">
                <Filter size={15} />
                Parsed query
              </div>
              <pre className="max-h-56 overflow-auto text-xs leading-relaxed text-zinc-600">
                {JSON.stringify(parsedQuery, null, 2)}
              </pre>
            </div>
          )}
        </aside>

        <section className="min-w-0">
          <MultimodalSearchBar onSearch={handleSearch} disabled={isLoading} />

          {aiMessage && (
            <div className="mt-5 rounded-md border border-emerald-200 bg-emerald-50 p-4">
              <div className="mb-2 flex items-center gap-2 font-semibold text-emerald-950">
                <Sparkles size={18} />
                Grounded recommendation
              </div>
              <p className="text-sm leading-6 text-emerald-950">{aiMessage}</p>
            </div>
          )}

          {evalReport && (
            <div className="mt-5 overflow-hidden rounded-md border border-zinc-200 bg-white">
              <div className="border-b border-zinc-200 px-4 py-3 font-semibold">Retrieval evaluation</div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[720px] text-left text-sm">
                  <thead className="bg-zinc-100 text-zinc-600">
                    <tr>
                      <th className="px-4 py-3">Mode</th>
                      <th className="px-4 py-3">Recall@10</th>
                      <th className="px-4 py-3">MRR</th>
                      <th className="px-4 py-3">NDCG@10</th>
                      <th className="px-4 py-3">Constraint</th>
                      <th className="px-4 py-3">Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(modes).map(([mode, metrics]) => (
                      <tr key={mode} className="border-t border-zinc-100">
                        <td className="px-4 py-3 font-medium">{mode}</td>
                        <td className="px-4 py-3">{metrics['Recall@10']}</td>
                        <td className="px-4 py-3">{metrics.MRR}</td>
                        <td className="px-4 py-3">{metrics['NDCG@10']}</td>
                        <td className="px-4 py-3">{metrics['Constraint Match Rate']}</td>
                        <td className="px-4 py-3">{metrics['Average Latency ms']} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {isLoading && (
            <div className="mt-8 flex items-center gap-3 rounded-md border border-zinc-200 bg-white p-4 text-zinc-600">
              <div className="h-5 w-5 animate-spin rounded-full border-2 border-zinc-300 border-t-zinc-950" />
              Searching local indexes and evidence chunks
            </div>
          )}

          {!isLoading && searchStatus && (
            <div className="mt-8 rounded-md border border-amber-200 bg-amber-50 p-4 text-amber-900">{searchStatus}</div>
          )}

          {!isLoading && !searchStatus && products.length === 0 && !evalReport && (
            <div className="mt-8 grid place-items-center rounded-md border border-dashed border-zinc-300 bg-white py-16 text-center">
              <ImageIcon className="mb-3 text-zinc-400" size={42} />
              <p className="max-w-md text-zinc-500">
                Search by text, image, or both. Results will include metadata, rerank reasons, and retrieved evidence.
              </p>
            </div>
          )}

          <ProductGrid products={products} apiBaseUrl={API_BASE_URL} />
        </section>
      </main>
    </div>
  );
}

export default App;
