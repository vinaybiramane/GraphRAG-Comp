# Plan 07 — Frontend (React SPA)

**Predecessor:** Plan 06 (API Layer) — merged  
**Spec ref:** §8 (Demo & Presentation Layer)

---

## Goal

A React SPA that makes the comparison *visible*. The core demo moment:
type a multi-hop question and watch GraphRAG Local find the path while
Traditional RAG struggles with isolated chunks.

---

## Stack

| Concern | Choice | Why |
|---------|--------|-----|
| Build | Vite 5 | Zero-config, <200ms HMR, TS native |
| UI | React 18 + TypeScript | Type-safe components |
| Styling | Tailwind CSS v3 | Utility-first, no design tokens needed |
| Server state | Native fetch + `useState` | No extra dependency for a POC |

---

## Pages (tabs, no router)

### Compare tab (default)
- Large question textarea + "Ask All Pipelines" button
- Pipeline selector: All / Traditional / Local / Global
- Route indicator: shows LOCAL or GLOBAL decision + matched pattern
- Answer grid: 3 cards side-by-side (stacked on mobile)
- Each card: answer text, latency badge, token count, collapsible provenance

### Evaluate tab
- "Run Evaluation" form (limit, pipeline subset)
- Run list (most recent first)
- Scorecard panel: per-category winner table + overall metrics

---

## File structure

```
frontend/
  index.html
  package.json
  vite.config.ts
  tsconfig.json
  tailwind.config.js
  postcss.config.js
  src/
    main.tsx          ← React entry point
    App.tsx           ← NavBar + tab state + root layout
    api.ts            ← typed fetch wrappers for every endpoint
    types.ts          ← TypeScript types mirroring API schemas
    components/
      NavBar.tsx
      QuestionInput.tsx
      RouteIndicator.tsx
      AnswerCard.tsx
      ScorecardPanel.tsx
      EvalView.tsx
```

---

## Acceptance criteria

- [ ] `npm run dev` starts on :5173 without errors
- [ ] `npm run build` produces dist/ without TypeScript errors
- [ ] Typing a question and clicking "Ask" shows 3 answer cards
- [ ] Route indicator updates immediately on question change (client-side)
- [ ] Evaluate tab lists runs and renders scorecard
- [ ] Works with the FakeLLM API (empty answers expected, no crashes)
