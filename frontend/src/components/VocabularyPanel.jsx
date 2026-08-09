import HudCard from './HudCard.jsx';

export default function VocabularyPanel({ vocabulary }) {
  const entries = vocabulary ? Object.entries(vocabulary) : [];
  return (
    <HudCard
      title={`Vocabulary (${entries.length} signs)`}
      right={
        entries.length > 0 && (
          <span className="chip good">
            <span className="dot" />
            {entries.length} classes
          </span>
        )
      }
      footer="Mirrors vocabulary.json on the backend"
    >
      <div className="vocab-grid">
        {entries.length === 0 && (
          <div style={{ color: 'var(--ink-3)', fontSize: 13 }}>
            Vocabulary not loaded — is the backend running?
          </div>
        )}
        {entries.map(([word, meta]) => (
          <div className="vocab-item" key={word}>
            <div className="v-word">{word}</div>
            <div className="v-phrase">{meta?.phrase ?? ''}</div>
          </div>
        ))}
      </div>
    </HudCard>
  );
}
