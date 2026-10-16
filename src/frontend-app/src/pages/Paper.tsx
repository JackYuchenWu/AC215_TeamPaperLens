import { useParams } from 'react-router-dom';
import { PaperDetail } from '../components/PaperDetail';

/** Deep link to one paper: /paper/:id */
export function Paper() {
  const { id = '' } = useParams();
  return (
    <section className="section tight">
      <div className="container" style={{ maxWidth: 820 }}>
        <PaperDetail paperId={id} />
      </div>
    </section>
  );
}
