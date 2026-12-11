import React, { useEffect, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";
import { Hexagon } from "lucide-react";
export function Aperture() {
  const reduce = useReducedMotion();
  const [loading, set] = useState(
    !reduce && document.readyState !== "complete",
  );
  useEffect(() => {
    const ready = () => set(false);
    window.addEventListener("load", ready);
    if (document.readyState === "complete") ready();
    return () => window.removeEventListener("load", ready);
  }, []);
  return loading ? (
    <div className="aperture" aria-label="Loading workspace">
      <motion.span className="brandcore" layoutId="brand-core">
        <svg viewBox="0 0 48 48">
          <circle
            cx="24"
            cy="24"
            r="20"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeDasharray="92 34"
          />
        </svg>
      </motion.span>
      <small>Loading workspace</small>
    </div>
  ) : (
    <motion.span
      className="brandcore"
      layoutId="brand-core"
      transition={{ type: "spring", stiffness: 180, damping: 24 }}
    >
      <Hexagon />
    </motion.span>
  );
}
