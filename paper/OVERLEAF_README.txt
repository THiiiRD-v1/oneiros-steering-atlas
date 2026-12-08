=== 60-Second Overleaf & ArXiv Compilation Guide ===

1. Create a new Blank Project on Overleaf (https://www.overleaf.com).
2. Upload paper.tex and references.bib from this folder.
3. Upload all 9 camera-ready PNG figures from figures/round1/ and figures/round2/:
   - fig1_scaling_law.png, fig2_residual_anatomy.png,
     fig3_causal_ortho_control.png, fig4_collapse_taxonomy.png
   - fig5_autopsy_jacobian.png, fig5b_autopsy_summary.png,
     fig6_depth_phase_maps.png, fig7_scale_and_controls.png, fig8_big_siblings.png
   (paper.tex automatically searches ./, ./figures/, ../figures/round1/, and ../figures/round2/.)
4. Hit Recompile (Compiler: pdfLaTeX). Zero custom class files needed!
