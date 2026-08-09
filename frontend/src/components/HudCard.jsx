// Generic card shell used across the dashboard.
export default function HudCard({ title, right, children, footer, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <div className="card-head">
          <span className="card-title">{title}</span>
          {right && <div>{right}</div>}
        </div>
      )}
      <div className="card-body">{children}</div>
      {footer && <div className="card-footer">{footer}</div>}
    </section>
  );
}
