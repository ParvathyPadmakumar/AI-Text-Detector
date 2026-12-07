import type { Metadata } from "next";
import "./styles.css";
export const metadata: Metadata = { title: "Text Signal | AI Text Research", description: "Experimental AI text likelihood estimates" };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="en"><body>{children}</body></html>; }
