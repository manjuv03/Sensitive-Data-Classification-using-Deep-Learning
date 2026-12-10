// Rule-based checks on the text that OCR finds in a picture.
// Each rule matches against the OCR words joined with single spaces, and the
// words that overlap a match are returned so they can be blurred.
(function () {
  'use strict';

  function luhn(digits) {
    let sum = 0, alt = false;
    for (let i = digits.length - 1; i >= 0; i--) {
      let d = digits.charCodeAt(i) - 48;
      if (alt) { d *= 2; if (d > 9) d -= 9; }
      sum += d; alt = !alt;
    }
    return sum % 10 === 0;
  }

  const onlyDigits = (s) => s.replace(/\D/g, '');
  const maskDigits = (s) => {
    const d = onlyDigits(s);
    return d.length <= 4 ? '••••' : '•••• ' + d.slice(-4);
  };
  const maskText = (s) => s.length <= 4 ? '••••' : s.slice(0, 2) + '•'.repeat(Math.min(s.length - 4, 8)) + s.slice(-2);

  // strong: a match on its own is enough to mark the picture Sensitive
  const RULES = [
    {
      type: 'card', label: 'Payment card number', phrase: 'a payment card number', strong: true,
      re: /\b(?:\d[ -]?){12,18}\d\b/g,
      test: (m) => { const d = onlyDigits(m); return d.length >= 13 && d.length <= 19 && luhn(d) && !/^(\d)\1+$/.test(d); },
      show: maskDigits, note: 'passes the Luhn checksum'
    },
    {
      type: 'aadhaar', label: 'Aadhaar number', phrase: 'an Aadhaar number', strong: true,
      re: /\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b/g,
      test: (m) => onlyDigits(m).length === 12, show: maskDigits
    },
    {
      type: 'pan', label: 'PAN number', phrase: 'a PAN number', strong: true,
      re: /\b[A-Z]{3}[PCHABGJLFT][A-Z]\d{4}[A-Z]\b/g, show: maskText
    },
    {
      type: 'ssn', label: 'Social security number', phrase: 'a social security number', strong: true,
      re: /\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b/g, show: maskDigits
    },
    {
      type: 'mrz', label: 'Passport or ID machine-readable line', phrase: 'a passport or ID machine-readable line', strong: true,
      re: /[A-Z0-9<«]{5,}(?:<<|««)[A-Z0-9<«]{3,}/g, show: (m) => maskText(m.replace(/«/g, '<'))
    },
    {
      type: 'iban', label: 'Bank account (IBAN)', phrase: 'a bank account number', strong: true,
      re: /\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b/g, show: maskText
    },
    {
      type: 'email', label: 'Email address', strong: false,
      re: /\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b/g, show: (m) => maskText(m.split('@')[0]) + '@' + m.split('@')[1]
    },
    {
      type: 'phone', label: 'Phone number', strong: false,
      re: /(?:\+\d{1,3}[ -]?)?\(?\d{3,5}\)?[ -]?\d{3,4}[ -]?\d{3,4}\b/g,
      test: (m) => { const n = onlyDigits(m).length; return n >= 10 && n <= 13; }, show: maskDigits
    },
    {
      type: 'date', label: 'Date', strong: false,
      re: /\b(?:0?[1-9]|[12]\d|3[01])[\/.\-](?:0?[1-9]|1[0-2])[\/.\-](?:19|20)?\d{2}\b|\b(?:0?[1-9]|1[0-2])[\/.\-](?:0?[1-9]|[12]\d|3[01])[\/.\-](?:19|20)\d{2}\b/g,
      show: (m) => m
    },
    {
      type: 'keyword', label: 'Identity document wording', strong: false,
      re: /\b(?:date of birth|d\.?o\.?b|passport|driv(?:er|ing)[' ]?s? licen[cs]e|licen[cs]e no|aadhaar|aadhar|permanent account number|income tax department|social security|account no|ifsc|valid thru|valid from|expiry|cardholder|card holder|national id|identity card|residence permit|password|username|signature)\b/gi,
      show: (m) => m.toLowerCase()
    }
  ];

  function find(words) {
    // Join words, remembering where each one starts and ends
    let text = '';
    const spans = words.map((w) => {
      const start = text.length;
      text += w.text;
      const span = [start, text.length];
      text += ' ';
      return span;
    });

    const found = [];
    const claimed = [];  // character ranges already explained by a stronger rule
    for (const rule of RULES) {
      rule.re.lastIndex = 0;
      let m;
      while ((m = rule.re.exec(text)) !== null) {
        const s = m.index, e = s + m[0].length;
        if (rule.test && !rule.test(m[0])) continue;
        if (claimed.some(([a, b]) => s < b && e > a)) continue;
        claimed.push([s, e]);
        const idx = [];
        spans.forEach(([a, b], i) => { if (s < b && e > a) idx.push(i); });
        found.push({ type: rule.type, label: rule.label, phrase: rule.phrase, strong: rule.strong, display: rule.show(m[0]), note: rule.note || '', words: idx });
      }
    }
    // One line per keyword type is enough
    const seen = new Set();
    return found.filter((f) => {
      if (f.type !== 'keyword') return true;
      if (seen.has(f.display)) return false;
      seen.add(f.display); return true;
    });
  }

  window.SDPatterns = { find, luhn };
})();
