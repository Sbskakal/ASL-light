import { useState } from "react";
import reactLogo from "./assets/react.svg";
import viteLogo from "./assets/vite.svg";
import heroImg from "./assets/hero.png";
import "./App.css";
import Appa from "./sign_demo_app.jsx";

function App() {
  const [count, setCount] = useState(0);

  return (
    <>
      <Appa />
    </>
  );
}

export default App;
