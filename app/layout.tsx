import type { Metadata } from "next";
import "./globals.css";

import Navbar from "@/components/ui/Navbar";

export const metadata: Metadata = {
  title: "Accessibility AI",
  description: "AI-powered accessibility platform",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="scroll-smooth" data-scroll-behavior="smooth">
      <body className="min-h-screen bg-background text-foreground antialiased">
        <Navbar />

        <main className="mx-auto max-w-7xl px-6 py-8 lg:px-8">
          {children}
        </main>
      </body>
    </html>
  );
}
