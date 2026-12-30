.. raw:: html

   <div id="tilt-demo" role="group" aria-label="Exponential tilting of 16 binary sequences">
     <div id="tilt-interactive" hidden>
       <div class="controls">
         <label for="tilt-mean">Target mean <output id="tilt-target" for="tilt-mean">2.00</output></label>
         <input id="tilt-mean" type="range" min="0.05" max="3.95" step="0.01" value="2">
         <div class="statistics">
           <span>Fitted tilt <i>β</i><sup>∗</sup> <output id="tilt-beta" for="tilt-mean" aria-label="Fitted tilt">0.00</output></span>
           <span>Sequence entropy <output id="tilt-entropy" for="tilt-mean" aria-label="Sequence entropy in nats">2.77</output> nats</span>
         </div>
         <button id="tilt-reset" type="button">Reset</button>
       </div>
       <svg id="tilt-chart" role="group" aria-label="Sequence probabilities and corresponding trait probabilities. Select a trait value for details."></svg>
       <div id="tilt-detail">
         <div id="tilt-totals" aria-live="polite"></div>
         <div id="tilt-names"></div>
       </div>
       <div id="tilt-hint">Select a trait value to see its sequences. Select a sequence to locate it in both plots.</div>
     </div>
     <p id="tilt-fallback">At mean 2, each sequence has probability 6.25% and the sequence entropy is 2.77 nats. The probabilities of trait values 0 through 4 are 6.25%, 25%, 37.5%, 25% and 6.25%.</p>
   </div>
