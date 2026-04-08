// ============================================================
// WanderBot — Travel Planning Chatbot
// script.js — NLP Engine + UI Logic
// ============================================================


// 🔑 Add your Gemini API key here
let GEMINI_API_KEY = '';

// Load the API key from the local .env file securely
async function loadEnvKey() {
  try {
    const res = await fetch('.env');
    if (res.ok) {
      const text = await res.text();
      const match = text.match(/GEMINI_API_KEY\s*=\s*(.+)/);
      if (match) {
        GEMINI_API_KEY = match[1].trim();
      }
    }
  } catch (err) {
    console.error('Could not load .env file:', err);
  }
}
loadEnvKey();

/**
 * Fetch a response from Gemini API for travel queries.
 */
async function fetchGeminiAnswer(userMessage) {
  if (!GEMINI_API_KEY || GEMINI_API_KEY.trim() === '') {
    return "API ERROR: Gemini API key is missing. Please check your .env file.";
  }

  try {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent?key=${GEMINI_API_KEY}`;
    
    // Give it a strong system instruction to act as a travel bot
    const systemPrompt = "You are WanderBot, an expert travel planning AI. Answer travel questions concisely. Use bullet points and emojis. If the question is NOT about travel, politely decline to answer. Do not use complex markdown like tables.";
    
    const requestBody = {
      contents: [
        { role: 'user', parts: [{ text: systemPrompt + "\\n\\nUser question: " + userMessage }] }
      ],
      generationConfig: {
        temperature: 0.7,
        maxOutputTokens: 4000,
      }
    };

    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(requestBody)
    });

    if (!res.ok) {
      const errorText = await res.text();
      console.error("Gemini API Error details:", errorText);
      return `API ERROR (${res.status}): ${errorText}`;
    }
    const data = await res.json();
    if (data.candidates && data.candidates[0].content.parts) {
      // Gemini 3 often splits responses into multiple parts (e.g. reasoning vs answer)
      const allText = data.candidates[0].content.parts.map(p => p.text || '').join('');
      if (allText) return allText;
    }
    return "API ERROR: Received empty response from Gemini.";
  } catch (err) {
    console.error("Gemini API Error:", err);
    return `API ERROR: Network or API failure - ${err.message}`;
  }
}

// ============================================================
// SECTION 1: NLP ENGINE — Core Concepts
// ============================================================

// 1. STOP WORDS — Common words that carry little semantic meaning
const STOP_WORDS = new Set([
  'a', 'an', 'the', 'is', 'it', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or', 'but',
  'with', 'from', 'by', 'as', 'this', 'that', 'my', 'me', 'i', 'we', 'our', 'you', 'your',
  'can', 'could', 'would', 'should', 'please', 'want', 'need', 'like', 'just', 'are',
  'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
  'will', 'shall', 'may', 'might', 'let', 'get', 'go', 'am', 'he', 'she', 'they', 'them',
  'what', 'which', 'who', 'how', 'when', 'where', 'why', 'its', 'some', 'any', 'all'
]);

// ── 2. TOKENIZER ──────────────────────────────────────────────
// Breaks raw input text into individual word tokens (lowercased)
function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^\w\s$€£₹]/g, ' ')   // keep currency symbols
    .split(/\s+/)
    .filter(t => t.length > 0);
}

// ── 3. STOPWORD REMOVAL ───────────────────────────────────────
// Filters out stop words leaving only content-bearing tokens
function removeStopwords(tokens) {
  return tokens.filter(t => !STOP_WORDS.has(t));
}

// ── 4. STEMMER (Porter-light) ─────────────────────────────────
// Rule-based suffix stripping to normalize word forms
// e.g.  "planning" → "plan", "hotels" → "hotel"
function stem(word) {
  const rules = [
    [/ational$/, 'ate'], [/tional$/, 'tion'], [/enci$/, 'ence'], [/anci$/, 'ance'],
    [/izing$/, 'ize'], [/ising$/, 'ise'], [/ation$/, 'ate'], [/ations$/, 'ate'],
    [/ness$/, ''], [/ment$/, ''], [/ments$/, ''], [/ful$/, ''],
    [/ing$/, ''], [/ed$/, ''], [/er$/, ''], [/est$/, ''],
    [/ly$/, ''], [/ies$/, 'y'], [/s$/, '']
  ];
  let w = word;
  for (const [rx, rep] of rules) {
    if (w.length > 4 && rx.test(w)) { w = w.replace(rx, rep); break; }
  }
  return w;
}

function stemTokens(tokens) {
  return tokens.map(stem);
}

// ── 5. NAMED ENTITY RECOGNITION (NER) ────────────────────────
// Detects locations, dates, budget amounts, durations, and people
const CITIES = [
  'paris', 'london', 'tokyo', 'rome', 'bali', 'bangkok', 'dubai', 'new york', 'singapore',
  'istanbul', 'barcelona', 'amsterdam', 'sydney', 'berlin', 'venice', 'prague', 'lisbon',
  'vienna', 'kyoto', 'maldives', 'santorini', 'hawaii', 'cancun', 'cairo', 'cape town',
  'mumbai', 'delhi', 'thailand', 'italy', 'france', 'japan', 'europe', 'spain', 'greece',
  'switzerland', 'australia', 'indonesia', 'mexico', 'egypt', 'india', 'usa', 'uk',
  'germany', 'portugal', 'austria',
  // New world destinations
  'new zealand', 'morocco', 'marrakech', 'iceland', 'rio de janeiro', 'peru', 'machu picchu',
  'zurich', 'seoul', 'hong kong', 'istanbul', 'maldives', 'phuket', 'florence', 'edinburgh',
  'montreal', 'new orleans', 'buenos aires', 'jordan', 'petra',
  // Indian destinations
  'goa', 'jaipur', 'rajasthan', 'kerala', 'agra', 'taj mahal', 'varanasi', 'hampi',
  'andaman', 'andaman islands', 'port blair', 'darjeeling', 'rishikesh', 'ladakh', 'leh',
  'munnar', 'ooty', 'kodaikanal', 'manali', 'shimla', 'amritsar', 'kolkata', 'chennai',
  'bengaluru', 'bangalore', 'hyderabad', 'mysore', 'mysuru', 'udaipur', 'jodhpur',
  'coorg', 'alleppey', 'alappuzha', 'khajuraho', 'ranthambore', 'jim corbett', 'kaziranga'
];

const MONTHS = [
  'january', 'february', 'march', 'april', 'may', 'june', 'july', 'august',
  'september', 'october', 'november', 'december',
  'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'sept', 'oct', 'nov', 'dec'
];

function extractEntities(text) {
  const low = text.toLowerCase();
  const entities = { locations: [], dates: [], budget: [], duration: [], people: [] };

  // Locations — match against known city/country list
  CITIES.forEach(c => {
    if (low.includes(c))
      entities.locations.push(c.replace(/\b\w/g, l => l.toUpperCase()));
  });

  // Budget — currency symbols + numbers
  const budgetMatch = text.match(/[\$€£₹]?\s*(\d[\d,]*)\s*(dollars?|usd|euro?s?|pound|inr|rupees?|k\b)?/gi);
  if (budgetMatch) entities.budget = [...new Set(budgetMatch.map(m => m.trim()))];

  // Duration — e.g. "5 days", "2 weeks"
  const durMatch = text.match(/(\d+)\s*(day|days|week|weeks|night|nights|month|months)/gi);
  if (durMatch) entities.duration = durMatch;

  // Dates / Months
  MONTHS.forEach(m => {
    if (low.includes(m)) entities.dates.push(m.replace(/\b\w/g, l => l.toUpperCase()));
  });
  const yearMatch = text.match(/20\d{2}/g);
  if (yearMatch) entities.dates.push(...yearMatch);

  // People count — e.g. "3 people", "2 adults"
  const pplMatch = text.match(/(\d+)\s*(people|persons?|adults?|travelers?|pax|of us|friends?|family)/gi);
  if (pplMatch) entities.people = pplMatch;

  return entities;
}

// ── 6. INTENT CLASSIFIER ─────────────────────────────────────
const INTENTS = {
  plan_trip: ['plan', 'trip', 'visit', 'travel', 'go', 'journey', 'vacation', 'holiday', 'explore', 'suggest', 'recommend', 'should i go'],
  itinerary: ['itinerary', 'schedule', 'day by day', 'agenda', 'program', 'route', 'days', 'week', 'plan my'],
  hotel: ['hotel', 'stay', 'accommodation', 'resort', 'hostel', 'airbnb', 'lodge', 'room', 'where to stay', 'guesthouse', 'sleep'],
  flight: ['flight', 'fly', 'airline', 'airport', 'ticket', 'airfare', 'book flight', 'cheapest flight', 'one way', 'round trip'],
  budget: ['budget', 'cost', 'price', 'cheap', 'affordable', 'expensive', 'money', 'spend', 'how much', 'per day', 'total cost', 'fee'],
  weather: ['weather', 'climate', 'temperature', 'rain', 'monsoon', 'season', 'best time', 'when to visit', 'hot', 'cold', 'humid', 'snow'],
  food: ['food', 'restaurant', 'eat', 'cuisine', 'dish', 'street food', 'must try', 'local food', 'dining', 'breakfast', 'lunch', 'dinner', 'drink', 'cafe'],
  activity: ['activity', 'activities', 'things to do', 'attraction', 'sightseeing', 'tour', 'adventure', 'visit', 'see', 'places', 'landmark'],
  beach: ['beach', 'sea', 'ocean', 'island', 'coastal', 'snorkel', 'surf', 'swim', 'dive', 'coral'],
  visa: ['visa', 'passport', 'entry', 'permit', 'document', 'requirement', 'apply', 'allowed', 'immigration', 'customs'],
  transport: ['transport', 'bus', 'train', 'metro', 'subway', 'taxi', 'cab', 'uber', 'rent', 'car', 'scooter', 'tuk tuk', 'get around', 'commute', 'ferry'],
  packing: ['pack', 'packing', 'bring', 'carry', 'luggage', 'bag', 'clothes', 'essentials', 'what to wear', 'suitcase', 'backpack'],
  safety: ['safe', 'safety', 'dangerous', 'crime', 'risk', 'pickpocket', 'scam', 'secure', 'is it safe', 'robbery', 'theft'],
  culture: ['culture', 'custom', 'etiquette', 'tradition', 'dress code', 'religion', 'respect', 'local custom', 'behaviour', 'manner', 'offensive', 'taboo'],
  language: ['language', 'speak', 'english', 'phrase', 'translate', 'communicate', 'local language', 'barrier', 'word'],
  currency: ['currency', 'money', 'cash', 'card', 'atm', 'exchange', 'rate', 'payment', 'dollar', 'euro', 'pound', 'accept'],
  health: ['vaccine', 'vaccination', 'health', 'medical', 'doctor', 'hospital', 'insurance', 'sick', 'medicine', 'malaria', 'yellow fever', 'covid', 'jab'],
  connectivity: ['sim', 'wifi', 'internet', 'data', 'roaming', 'signal', 'network', 'connected', 'phone', 'esim', 'hotspot'],
  solo_travel: ['solo', 'alone', 'by myself', 'single traveler', 'solo female', 'travelling alone', 'independent', 'backpacker'],
  family_travel: ['family', 'kids', 'children', 'toddler', 'baby', 'child friendly', 'family friendly', 'with kids', 'parents'],
  honeymoon: ['honeymoon', 'romantic', 'couple', 'anniversary', 'romance', 'newlywed', 'proposal', 'intimate', 'getaway'],
  shopping: ['shop', 'shopping', 'buy', 'market', 'souvenir', 'mall', 'bazaar', 'boutique', 'local craft', 'gift', 'what to buy'],
  nightlife: ['nightlife', 'bar', 'pub', 'club', 'party', 'nightclub', 'disco', 'drink', 'cocktail', 'night out', 'entertainment'],
  photography: ['photo', 'photography', 'instagram', 'picture', 'spot', 'selfie', 'view', 'scenery', 'sunrise', 'sunset', 'iconic', 'shoot'],
  daytrip: ['day trip', 'nearby', 'excursion', 'side trip', 'from here', 'distance', 'around', 'close to', 'neighbour'],
  insurance: ['insurance', 'travel insurance', 'cover', 'medical cover', 'cancel', 'refund', 'emergency cover', 'claim'],
  emergency: ['emergency', 'lost passport', 'stolen', 'help', 'embassy', 'consulate', 'urgent', 'accident', 'ambulance', 'police'],
  comparison: ['vs', 'versus', 'or', 'compare', 'difference', 'better', 'which is better', 'prefer', 'choose between'],
  greeting: ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'howdy', 'start', 'begin', 'help me'],
  thanks: ['thank', 'thanks', 'thank you', 'great', 'awesome', 'wonderful', 'perfect', 'helpful', 'appreciate'],
};


function classifyIntent(tokens) {
  const stemmed = stemTokens(tokens);
  const scores = {};

  for (const [intent, keywords] of Object.entries(INTENTS)) {
    scores[intent] = 0;
    for (const kw of keywords) {
      if (tokens.some(t => t.includes(kw)) || stemmed.some(t => t.includes(stem(kw))))
        scores[intent]++;
    }
  }

  const sorted = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  return sorted[0][1] > 0 ? sorted[0][0] : 'general';
}

// ── 7. SENTIMENT ANALYSIS (Lexicon-based) ────────────────────
// Counts positive/negative words from a curated lexicon
const POS_WORDS = new Set([
  'amazing', 'awesome', 'great', 'wonderful', 'beautiful', 'love', 'excited',
  'happy', 'fantastic', 'excellent', 'perfect', 'best', 'incredible', 'stunning',
  'gorgeous', 'enjoy', 'good', 'nice', 'lovely', 'brilliant', 'fabulous', 'cheap',
  'affordable', 'dream'
]);

const NEG_WORDS = new Set([
  'hate', 'terrible', 'bad', 'awful', 'expensive', 'boring', 'worst', 'poor',
  'dangerous', 'dirty', 'disappointing', 'overrated', 'avoid', 'scary', 'unsafe',
  'crowded', 'difficult'
]);

function analyzeSentiment(tokens) {
  let pos = 0, neg = 0;
  tokens.forEach(t => {
    if (POS_WORDS.has(t)) pos++;
    if (NEG_WORDS.has(t)) neg++;
  });
  if (pos > neg) return { label: 'Positive 😊', cls: 'sent-pos' };
  if (neg > pos) return { label: 'Negative 😟', cls: 'sent-neg' };
  return { label: 'Neutral 😐', cls: 'sent-neu' };
}

// ============================================================
// SECTION 2: KNOWLEDGE BASE
// ============================================================

// Removed hardcoded destination databases (DEST_INFO, DEST_META) as API handles all lookups

function buildNLPPanel(tokens, noStop, entities, intent, sentiment) {
  const tokHtml = tokens.slice(0, 12).map(t => `<span class="token">${t}</span>`).join('');
  const filtHtml = noStop.slice(0, 10).map(t => `<span class="token">${t}</span>`).join('');
  let nerHtml = '';
  entities.locations.forEach(l => nerHtml += `<span class="ner-entity ner-loc">📍${l}</span>`);
  entities.dates.forEach(d => nerHtml += `<span class="ner-entity ner-date">📅${d}</span>`);
  entities.budget.forEach(b => nerHtml += `<span class="ner-entity ner-num">💰${b}</span>`);
  entities.duration.forEach(d => nerHtml += `<span class="ner-entity ner-dur">⏱️${d}</span>`);
  return `
    <div class="nlp-panel">
      <div class="nlp-panel-title">⚙️ NLP Pipeline Analysis</div>
      <div class="nlp-row"><span class="nlp-label">Tokens:</span>${tokHtml}</div>
      <div class="nlp-row"><span class="nlp-label">Filtered:</span>${filtHtml || '<span style="color:#555">—</span>'}</div>
      <div class="nlp-row"><span class="nlp-label">Entities:</span>${nerHtml || '<span style="color:#555">None detected</span>'}</div>
      <div class="nlp-row"><span class="nlp-label">Intent:</span><span class="intent-badge">${intent.replace('_', ' ').toUpperCase()}</span></div>
      <div class="nlp-row"><span class="nlp-label">Sentiment:</span><span class="sent-badge ${sentiment.cls}">${sentiment.label}</span></div>
    </div>`;
}

function bold(text) {
  return text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>').replace(/\n/g, '<br>');
}

// ============================================================
// SECTION 3: RESPONSE GENERATOR
// ============================================================

function generateResponse(text) {
  const tokens = tokenize(text);
  const noStop = removeStopwords(tokens);
  const entities = extractEntities(text);
  const intent = classifyIntent(tokens);
  const sentiment = analyzeSentiment(tokens);
  const nlpPanel = buildNLPPanel(tokens, noStop, entities, intent, sentiment);

  // ── 🚨 EXCLUSIVE GEMINI API MODE ──────────
  // By user request: bypass all local intent routing and local datasets.
  // Every request goes exclusively to the Gemini API!
  return { text: null, extra: '', nlpPanel, needsApiLookup: true };


// Dead code removed
}


// ============================================================
// SECTION 4: UI LOGIC
// ============================================================

function scrollToBottom() {
  const el = document.getElementById('chatMessages');
  el.scrollTop = el.scrollHeight;
}

function appendMessage(role, html, extraHtml, nlpPanelHtml) {
  const msgs = document.getElementById('chatMessages');
  const div = document.createElement('div');
  div.className = `msg ${role}`;

  if (role === 'user') {
    div.innerHTML = `
      <div class="avatar user">👤</div>
      <div class="bubble-wrap">
        <div class="bubble user">${html}</div>
      </div>`;
  } else {
    div.innerHTML = `
      <div class="avatar bot">🤖</div>
      <div class="bubble-wrap">
        <div class="bubble bot">${html}</div>
        ${extraHtml ? `<div>${extraHtml}</div>` : ''}
        ${nlpPanelHtml ? nlpPanelHtml : ''}
      </div>`;
  }

  msgs.appendChild(div);
  scrollToBottom();
}

function showTyping() {
  const msgs = document.getElementById('chatMessages');
  const div = document.createElement('div');
  div.id = 'typingIndicator';
  div.className = 'msg bot';
  div.innerHTML = `
    <div class="avatar bot">🤖</div>
    <div class="bubble bot">
      <div class="typing"><span></span><span></span><span></span></div>
    </div>`;
  msgs.appendChild(div);
  scrollToBottom();
}

function removeTyping() {
  const el = document.getElementById('typingIndicator');
  if (el) el.remove();
}

async function handleSend() {
  const inp = document.getElementById('userInput');
  const text = inp.value.trim();
  if (!text) return;

  inp.value = '';
  inp.style.height = 'auto';
  document.getElementById('suggestions').style.display = 'none';

  appendMessage('user', text, '', null);
  showTyping();

  // Simulate NLP processing delay
  await new Promise(r => setTimeout(r, 700 + Math.random() * 600));

  const res = generateResponse(text);
  
  if (!res.needsApiLookup) {
    removeTyping();
    appendMessage('bot', res.text, res.extra, res.nlpPanel);
    return;
  }

  // Call Gemini API
  let apiResult = await fetchGeminiAnswer(text);

  removeTyping();

  if (apiResult) {
    // Format Gemini's markdown response to basic HTML for display
    const formattedHtml = apiResult
      .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.*?)\*/g, '<em>$1</em>')
      .replace(/\n/g, '<br>');
    
    appendMessage('bot', formattedHtml, res.extra, res.nlpPanel);
  } else {
    // Final fallback if Gemini utterly fails to even return an error string
    const fallbackText = bold("⚠️ Unexpected error: Could not reach Gemini API.");
    appendMessage('bot', fallbackText, res.extra, res.nlpPanel);
  }
}

function quickSend(el) {
  // Strip leading emoji from chip label before sending
  document.getElementById('userInput').value = el.textContent.replace(/^[^\w\s]*\s*/, '').trim();
  handleSend();
}

// ── Auto-resize textarea ──────────────────────────────────────
document.getElementById('userInput').addEventListener('input', function () {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 120) + 'px';
});

// ── Send on Enter (Shift+Enter = new line) ────────────────────
document.getElementById('userInput').addEventListener('keydown', function (e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    handleSend();
  }
});

// ── Animated Background: Stars + Floating Icons ───────────────
(function () {
  for (let i = 0; i < 60; i++) {
    const s = document.createElement('div');
    s.className = 'star';
    const sz = Math.random() * 2 + 0.5;
    s.style.cssText = `
      width:${sz}px; height:${sz}px;
      left:${Math.random() * 100}%;
      top:${Math.random() * 100}%;
      animation-delay:${Math.random() * 4}s;
      animation-duration:${3 + Math.random() * 4}s;`;
    document.body.appendChild(s);
  }

  ['✈️', '🗺️', '🧭', '🏔️', '🌴', '🌍'].forEach((ic, i) => {
    const fl = document.createElement('div');
    fl.className = 'float-icon';
    fl.textContent = ic;
    fl.style.cssText = `
      left:${10 + i * 15}%;
      top:${20 + Math.random() * 60}%;
      animation-delay:${i * 2}s;`;
    document.body.appendChild(fl);
  });
})();

// ── Initial Welcome Message ───────────────────────────────────
setTimeout(() => {
  appendMessage(
    'bot',
    `Hello! I'm <strong>WanderBot</strong> ✈️ — your NLP-powered travel planning assistant!<br><br>
     I use <strong>core NLP techniques</strong> to understand your queries:<br>
     • 🔤 <strong>Tokenization</strong> — splitting your text into words<br>
     • 🚫 <strong>Stopword Removal</strong> — filtering common words<br>
     • 🏷️ <strong>NER</strong> — detecting places, dates &amp; budgets<br>
     • 🎯 <strong>Intent Detection</strong> — understanding what you want<br>
     • 💬 <strong>Sentiment Analysis</strong> — reading your travel mood<br><br>
     Where in the world would you like to go? 🌍`,
    '',
    null
  );
}, 500);
