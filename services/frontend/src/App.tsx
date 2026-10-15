import { Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { About } from './pages/About';
import { Evaluation } from './pages/Evaluation';
import { Home } from './pages/Home';
import { NotFound } from './pages/NotFound';
import { Paper } from './pages/Paper';
import { Search } from './pages/Search';

export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="search" element={<Search />} />
        <Route path="paper/:id" element={<Paper />} />
        <Route path="about" element={<About />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
