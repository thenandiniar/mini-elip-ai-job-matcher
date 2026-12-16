const modelUrl = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const modelId = 'Xenova/all-MiniLM-L6-v2';

function tokens(value) {
  return value.toLowerCase().match(/[a-z0-9]+(?:[+#]+|(?:[./-][a-z0-9]+)*)/g) || [];
}

function searchText(job) {
  return job.title + '. ' + job.skills.join(', ') + '. ' + job.description;
}

async function jsonAsset(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error('The demo catalog is unavailable. Try refreshing.');
  return response.json();
}

let catalog;
let encoder;

async function queryVector(query) {
  if (!encoder) {
    encoder = import(modelUrl).then(({ env, pipeline }) => {
      env.allowLocalModels = false;
      env.backends.onnx.wasm.numThreads = 1;
      return pipeline('feature-extraction', modelId, { dtype: 'q8', device: 'wasm' });
    });
  }
  try {
    const extract = await encoder;
    const tensor = await extract(query, { pooling: 'mean', normalize: true });
    return tensor.data;
  } catch (error) {
    encoder = undefined;
    throw error;
  }
}

function bm25(jobs, query) {
  const documents = jobs.map(job => tokens(searchText(job)));
  const average = documents.reduce((sum, document) => sum + document.length, 0) / documents.length;
  return documents.map(doc => Array.from(new Set(tokens(query))).reduce((score, word) => {
    const frequency = doc.filter(term => term === word).length;
    if (!frequency) return score;
    const seen = documents.filter(document => document.includes(word)).length;
    const idf = Math.log1p((documents.length - seen + 0.5) / (seen + 0.5));
    return score + idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * doc.length / average));
  }, 0));
}

export function rank(jobs, vectors, queryVector, preferences, skills) {
  const query = [preferences, ...skills].join(' ');
  const lexical = bm25(jobs, query);
  const dense = queryVector && jobs.map(job =>
    vectors[job.id].reduce((score, weight, i) => score + weight * queryVector[i], 0)
  );
  const fused = new Map();
  for (const scores of dense ? [lexical, dense] : [lexical]) {
    const order = jobs.map((job, index) => ({ job, score: scores[index] }))
      .filter(item => scores === dense || item.score > 0)
      .sort((a, b) => b.score - a.score || a.job.id.localeCompare(b.job.id));
    order.forEach(({ job }, index) => fused.set(job.id, (fused.get(job.id) || 0) + 1 / (61 + index)));
  }
  const declared = new Set(skills.map(skill => tokens(skill).join(' ')));
  return jobs.filter(job => fused.has(job.id)).map(job => {
    const matched = job.skills.filter(skill => declared.has(tokens(skill).join(' ')));
    const missing = job.skills.filter(skill => !declared.has(tokens(skill).join(' ')));
    const retrieval = fused.get(job.id);
    const strength = Math.min(retrieval * 60 / (dense ? 2 : 1), 1);
    return {
      job,
      relevance: 0.65 * strength + 0.35 * (matched.length / (job.skills.length || 1)),
      retrieval,
      matched_skills: matched,
      skills_to_review: missing,
      rationale: 'Your skills list covers ' + matched.length + ' of ' + job.skills.length + ' listed skills.',
    };
  }).sort((a, b) => b.relevance - a.relevance || b.retrieval - a.retrieval || a.job.id.localeCompare(b.job.id))
    .slice(0, 5);
}

export async function demoSearch({ preferences, skills }) {
  if (!preferences.trim() || skills.length > 40 || skills.some(skill => skill.length > 80)) {
    throw new Error('Enter a search and up to 40 skills of 80 characters each.');
  }
  catalog ||= Promise.all([jsonAsset('jobs.json'), jsonAsset('vectors.json')])
    .catch(error => { catalog = undefined; throw error; });
  const [jobs, vectors] = await catalog;
  let vector;
  let timer;
  try {
    vector = await Promise.race([
      queryVector([preferences, ...skills].join(' ')),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('Embedding model download timed out')), 25000);
      }),
    ]);
  } catch {
    // Browser or CDN restrictions still allow a lexical search.
  } finally {
    clearTimeout(timer);
  }
  return {
    ranking: vector ? 'browser_hybrid' : 'browser_lexical',
    matches: rank(jobs, vectors, vector, preferences, skills),
  };
}
