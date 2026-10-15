import { Link } from 'react-router-dom';

export function NotFound() {
  return (
    <div className="container">
      <div className="state">
        <h1 className="title-1">Page not found</h1>
        <p>The page you're looking for doesn't exist.</p>
        <Link className="btn btn-primary btn-lg" to="/">Back to search</Link>
      </div>
    </div>
  );
}
