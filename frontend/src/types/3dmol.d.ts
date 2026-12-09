// 3Dmol ships no type declarations. We touch only a handful of viewer methods, so
// the surface is declared narrowly here rather than leaking `any` through the app.
declare module '3dmol/build/3Dmol.js' {
  export interface Viewer {
    addModel(data: string, format: string): unknown
    setStyle(sel: object, style: object): void
    addStyle(sel: object, style: object): void
    addResLabels(sel: object, style: object): void
    setClickable(
      sel: object,
      clickable: boolean,
      cb: (atom: { resi?: number | string }) => void,
    ): void
    zoomTo(sel?: object): void
    render(): void
    clear(): void
  }
  export function createViewer(
    element: HTMLElement | string,
    config?: { backgroundColor?: string; antialias?: boolean; id?: string },
  ): Viewer
}
