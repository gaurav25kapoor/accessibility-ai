"use client";

import { motion } from "framer-motion";
import SignInterpreterPanel from "@/components/sign-interpreter/SignInterpreterPanel";

export default function SignInterpreterPage() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: "easeOut" }}
      className="space-y-8"
    >
      <SignInterpreterPanel />
    </motion.div>
  );
}
