/*=====================================================================
 Airbnb nightly price prediction | Minneapolis-Saint Paul
 Models: LASSO (GLMSELECT), decision tree (HPSPLIT), forest (HPFOREST)

 HOW TO RUN
  1. Put listings.csv in the folder named in &INPUT_DIR.
  2. Run the whole program in SAS Studio. Outputs go to a subfolder named
     for the switch settings (for example Airbnb_Rewrite_HOST_s1).
  3. Switches in PART 1 control the split type and outlier handling.
     Run once with DROP_SUSPECT=1 and once with DROP_SUSPECT=0. The second
     run prints a side-by-side comparison at the end of PART 11.

 DESIGN CHOICES (all documented where they happen)
  - Scope: listings with a valid price and at least one review.
    Unreviewed listings have no rating, so they cannot be scored by a
    model that uses review_scores_rating.
  - Outliers: probable price errors are flagged by transparent rules,
    printed for review, and removed unless DROP_SUSPECT=0.
  - Split: 80/20 by HOST so the same host never appears in both samples.
  - Forest settings are tuned on a validation slice of the TRAINING data.
  - Test data are touched only for final scoring.
  - Repeated host-grouped splits show how stable the model ranking is.
=====================================================================*/

/*---------------------------------------------------------------
 PART 1: SETUP, SWITCHES AND MACROS
---------------------------------------------------------------*/
%let input_dir=.;  /* folder that holds listings.csv */
%let seed=20261104;
%let split_type=HOST;     /* HOST = whole hosts held out; LISTING = simple random split */
%let drop_suspect=1;      /* 1 = remove flagged probable price errors; 0 = keep them */
%let reps=10;             /* repeated splits in PART 12 (try 25 for tighter intervals) */
%let vtry=5;              /* forest defaults; PART 8 replaces them with tuned values */
%let leaf=5;
%let runtag=&split_type._s&drop_suspect;

%let project=&input_dir/Airbnb_Rewrite_v2_&runtag;  /* outputs for this run */
options validvarname=v7 compress=yes dlcreatedir;
libname airbnb "&project";
options nodlcreatedir;
ods graphics on;
ods html5(id=proj) path="&project" (url=none)
    file="Airbnb_Project_&runtag..html" options(bitmap_mode='inline');

/* Predictors. XBASE feeds all three models. The squared terms in XSQ are
   centered at fixed constants and are added for the LASSO only, because
   trees and forests capture curvature without help. */
%let xbase=log_capacity bath_count log_min_nights log_reviews log_host_count
    avail_year log_dist_mpls log_dist_stp review_scores_rating superhost
    parking aircon log_amen
    room_private room_other
    prop_apt prop_guest prop_cabin prop_hotel prop_other
    co_ramsey co_dakota co_wash co_anoka co_other;
%let xsq=log_capacity_c2 log_min_nights_c2;
%let xlin=&xbase &xsq;
%let cont=log_capacity bath_count log_min_nights log_reviews log_host_count
    avail_year review_scores_rating log_dist_mpls log_dist_stp log_amen;

/* Split a dataset into Train/Test. MODE=HOST samples hosts, not rows. */
%macro make_split(in=, out=, rate=0.8, seed=, mode=HOST);
    %if %upcase(&mode)=HOST %then %do;
        proc sort data=&in(keep=host_id) out=work._hosts nodupkey;
            by host_id;
        run;

        proc surveyselect data=work._hosts out=work._hosts_sel method=srs
                samprate=&rate seed=&seed outall noprint;
        run;

        proc sql;
            create table &out as
            select a.*, b.Selected
            from &in as a left join work._hosts_sel as b
            on a.host_id=b.host_id;
        quit;
    %end;
    %else %do;
        proc surveyselect data=&in out=&out method=srs samprate=&rate
                seed=&seed outall noprint;
        run;
    %end;
%mend make_split;

/* Turn the Selected flag into a Train/Test label. */
%macro label_split(in=, out=);
    data &out;
        set &in;
        length sample $5;
        if Selected=1 then sample='Train';
        else sample='Test';
        drop Selected;
    run;
%mend label_split;

/* Score one model's predictions: Duan smearing factor from TRAINING rows. */
%macro assess_one(ds=, label=, out=);
    %local smear;

    proc sql noprint;
        select mean(exp(log_price-pred_log)) into :smear trimmed
        from &ds where sample='Train' and not missing(pred_log);
    quit;

    data work._one;
        length model $10;
        set &ds;
        model="&label";
        pred_price=exp(pred_log)*&smear;
        pred_naive=exp(pred_log);
        keep row_id model sample price log_price pred_log pred_price pred_naive;
    run;

    proc append base=&out data=work._one force;
    run;

%mend assess_one;

/* Fit LASSO, tree and forest on the Train rows of DATA and score all rows.
   DATA must contain SAMPLE, ROW_ID, PRICE, LOG_PRICE and the predictors. */
%macro fit_models(data=, tag=, codedir=, quiet=0);
    %local pl mprice mlog;
    %if &quiet=1 %then %let pl=none;
    %else %let pl=all;

    data work.&tag._tr;
        set &data;
        where sample='Train';
    run;

    /* --- LASSO: penalty chosen by 10-fold cross-validation --- */
    ods output ParameterEstimates=work.&tag._lasso_parms
               SelectionSummary=work.&tag._lasso_path;

    proc glmselect data=work.&tag._tr seed=&seed plots=&pl;
        model log_price=&xlin / selection=lasso(choose=cv stop=none)
            cvmethod=random(10);
        code file="&codedir/&tag._lasso.sas";
    run;

    data work.&tag._s_lasso;
        set &data;
        %include "&codedir/&tag._lasso.sas";
        pred_log=P_log_price;
        keep row_id sample price log_price pred_log;
    run;

    /* --- Decision tree: variance splits, cost-complexity pruning --- */
    proc hpsplit data=work.&tag._tr seed=&seed maxdepth=10 minleafsize=20
            cvmethod=random(10) cvmodelfit;
        model log_price=&xbase;
        grow variance;
        prune costcomplexity;
        code file="&codedir/&tag._tree.sas";
    run;

    data work.&tag._s_tree;
        set &data;
        %include "&codedir/&tag._tree.sas";
        pred_log=P_log_price;
        keep row_id sample price log_price pred_log;
    run;

    /* --- Random forest --- */
    ods output FitStatistics=work.&tag._forest_fit
               VariableImportance=work.&tag._importance;

    proc hpforest data=work.&tag._tr seed=&seed maxtrees=300
            vars_to_try=&vtry maxdepth=20 leafsize=&leaf;
        input &xbase / level=interval;
        target log_price / level=interval;
        save file="&codedir/&tag._forest.bin";
    run;

    proc hp4score data=&data;
        id row_id sample price log_price;
        score file="&codedir/&tag._forest.bin" out=work.&tag._forest_raw;
    run;

    data work.&tag._s_forest;
        set work.&tag._forest_raw;
        pred_log=P_log_price;
        keep row_id sample price log_price pred_log;
    run;

    /* --- Common assessment, baseline included --- */
    proc sql noprint;
        select mean(price), mean(log_price) into :mprice trimmed, :mlog trimmed
        from work.&tag._tr;
    quit;

    proc datasets lib=work nolist nowarn;
        delete &tag._err / memtype=data;
    quit;

    %assess_one(ds=work.&tag._s_lasso,  label=LASSO,  out=work.&tag._err);
    %assess_one(ds=work.&tag._s_tree,   label=Tree,   out=work.&tag._err);
    %assess_one(ds=work.&tag._s_forest, label=Forest, out=work.&tag._err);

    data work._base;
        length model $10;
        set work.&tag._s_lasso(keep=row_id sample price log_price);
        model='Baseline';
        pred_log=&mlog;
        pred_price=&mprice;
        pred_naive=&mprice;
    run;

    proc append base=work.&tag._err data=work._base force;
    run;

    data work.&tag._err2;
        set work.&tag._err;
        sq_log=(log_price-pred_log)**2;
        sst_log=(log_price-&mlog)**2;
        sq_dol=(price-pred_price)**2;
        ae_dol=abs(price-pred_price);
        ae_naive=abs(price-pred_naive);
    run;

    proc means data=work.&tag._err2 noprint nway;
        class model sample;
        var pred_log sq_log sst_log sq_dol ae_dol ae_naive;
        output out=work.&tag._m1(drop=_type_ rename=(_freq_=N))
            n(pred_log)=N_scored mean(sq_log)=msq_log sum(sq_log)=sse_log_sum
            sum(sst_log)=sst_log_sum mean(sq_dol)=msq_dol
            mean(ae_dol)=MAE_dollars median(ae_naive)=MedAE_dollars_naive;
    run;

    data work.&tag._metrics;
        set work.&tag._m1;
        RMSE_log=sqrt(msq_log);
        R2_log=1-sse_log_sum/sst_log_sum;
        RMSE_dollars=sqrt(msq_dol);
        format RMSE_log R2_log 8.4 RMSE_dollars MAE_dollars MedAE_dollars_naive dollar12.2;
        keep model sample N N_scored RMSE_log R2_log RMSE_dollars MAE_dollars
            MedAE_dollars_naive;
    run;

    proc sort data=work.&tag._metrics;
        by descending sample model;
    run;

%mend fit_models;

/* Tune forest settings on a validation slice of the TRAINING data only. */
%macro tune_forest(data=, codedir=, vtry_list=8 12 16 25, leaf_list=1 3 5 10);
    %local i j v l err vmin lmax;

    %make_split(in=&data, out=work.tune_raw, rate=0.75,
        seed=%eval(&seed+999), mode=&split_type);
    %label_split(in=work.tune_raw, out=work.tune_all);

    data work.tune_fit work.tune_val;
        set work.tune_all;
        if sample='Train' then output work.tune_fit;
        else output work.tune_val;
    run;

    proc datasets lib=work nolist nowarn;
        delete tune_results / memtype=data;
    quit;

    ods graphics off;
    ods select none;

    %do i=1 %to %sysfunc(countw(&vtry_list));
        %let v=%scan(&vtry_list, &i);
        %do j=1 %to %sysfunc(countw(&leaf_list));
            %let l=%scan(&leaf_list, &j);

            proc hpforest data=work.tune_fit seed=&seed maxtrees=200
                    vars_to_try=&v maxdepth=20 leafsize=&l;
                input &xbase / level=interval;
                target log_price / level=interval;
                save file="&codedir/tune_forest.bin";
            run;

            proc hp4score data=work.tune_val;
                id row_id log_price;
                score file="&codedir/tune_forest.bin" out=work.tune_pred;
            run;

            proc sql noprint;
                select sqrt(mean((log_price-P_log_price)**2)) into :err trimmed
                from work.tune_pred;
            quit;

            data work._tune_one;
                vtry=&v;
                leaf=&l;
                valid_rmse_log=&err;
            run;

            proc append base=work.tune_results data=work._tune_one force;
            run;
        %end;
    %end;

    proc sort data=work.tune_results;
        by valid_rmse_log;
    run;

    data _null_;
        set work.tune_results(obs=1);
        call symputx('vtry', vtry, 'G');
        call symputx('leaf', leaf, 'G');
    run;

    ods select all;
    ods graphics on;

    proc sql noprint;
        select min(vtry), max(leaf) into :vmin trimmed, :lmax trimmed
        from work.tune_results;
    quit;

    %if &vtry=&vmin or &leaf=&lmax %then
        %put NOTE: The best forest setting sits at the low VARS_TO_TRY or high LEAFSIZE edge of the grid. Consider extending it.;

    title 'Forest tuning: validation log RMSE (training data only)';
    proc print data=work.tune_results noobs;
        format valid_rmse_log 8.4;
    run;
    title;

    %put NOTE: Forest settings chosen: VARS_TO_TRY=&vtry LEAFSIZE=&leaf;
%mend tune_forest;

/* Repeat the whole comparison on several host-grouped (or listing) splits. */
%macro repeat_splits(n=);
    %local i;

    proc datasets lib=work nolist nowarn;
        delete rep_all_metrics / memtype=data;
    quit;

    ods graphics off;
    ods select none;

    %do i=1 %to &n;
        %make_split(in=airbnb.prepared, out=work.rep_raw, rate=0.8,
            seed=%eval(&seed+&i), mode=&split_type);
        %label_split(in=work.rep_raw, out=work.rep_all);
        %fit_models(data=work.rep_all, tag=rep,
            codedir=%sysfunc(pathname(work)), quiet=1);

        data work.rep_one;
            set work.rep_metrics;
            rep=&i;
        run;

        proc append base=work.rep_all_metrics data=work.rep_one force;
        run;
    %end;

    ods select all;
    ods graphics on;
%mend repeat_splits;

/* Paired differences between models across the repeated splits (test rows). */
%macro paired(var=);
    proc sort data=work.rep_all_metrics(where=(sample='Test')) out=work.rt;
        by rep;
    run;

    proc transpose data=work.rt out=work.rt_wide(drop=_name_);
        by rep;
        id model;
        var &var;
    run;

    data work.rt_diff;
        set work.rt_wide;
        LASSO_minus_Forest=LASSO-Forest;
        LASSO_minus_Tree=LASSO-Tree;
        Tree_minus_Forest=Tree-Forest;
    run;

    title "Paired test differences in &var across repeated splits (negative = first model better)";
    proc means data=work.rt_diff n mean std stderr lclm uclm maxdec=4;
        var LASSO_minus_Forest LASSO_minus_Tree Tree_minus_Forest;
    run;
    title;
%mend paired;

/* Compare this run's test metrics with the other DROP_SUSPECT setting. The
   other run must already exist. Its host split can differ slightly because
   removing listings changes the host list, so treat gaps as approximate. */
%macro compare_runs;
    %local other other_dir;
    %let other=%eval(1-&drop_suspect);
    %let other_dir=&input_dir/Airbnb_Rewrite_v2_&split_type._s&other;

    %if %sysfunc(fileexist(&other_dir/metrics.sas7bdat)) %then %do;
        libname alt "&other_dir" access=readonly;

        proc sql;
            create table work.cmp as
            select a.model,
                   a.RMSE_log as RMSE_log_this format=8.4,
                   b.RMSE_log as RMSE_log_other format=8.4,
                   a.MAE_dollars as MAE_this format=dollar12.2,
                   b.MAE_dollars as MAE_other format=dollar12.2,
                   a.RMSE_dollars as RMSE_dol_this format=dollar12.2,
                   b.RMSE_dollars as RMSE_dol_other format=dollar12.2
            from airbnb.metrics as a inner join alt.metrics as b
                 on a.model=b.model and a.sample=b.sample
            where a.sample='Test';
        quit;

        title "Test metrics: this run (drop_suspect=&drop_suspect) versus drop_suspect=&other";
        proc print data=work.cmp noobs;
        run;
        title;

        libname alt clear;
    %end;
    %else %put NOTE: The drop_suspect=&other run was not found, so no comparison was made.;
%mend compare_runs;

/*---------------------------------------------------------------
 PART 2: IMPORT THE CSV (brief task 1)
 PROC IMPORT can split quoted text at embedded line breaks, so flatten
 them in a copy and leave the original file unchanged.
---------------------------------------------------------------*/
data _null_;
    infile "&input_dir/listings.csv" recfm=n;
    file "&project/listings_singleline.csv" recfm=n;
    length c $1;
    retain quoted 0;
    input c $char1.;
    if c='"' then quoted=1-quoted;
    if quoted and c in ('0D'x, '0A'x) then c=' ';
    put c $char1.;
run;

proc import datafile="&project/listings_singleline.csv" out=airbnb.listings_raw
        dbms=csv replace;
    guessingrows=max;
    getnames=yes;
run;

title 'Imported variables';
proc contents data=airbnb.listings_raw varnum;
run;

title 'First five listings';
proc print data=airbnb.listings_raw(obs=5) noobs;
    var listing_url neighbourhood_cleansed room_type accommodates price;
run;
title;

/* Check the log: row and column counts should match the file you downloaded. */

/*---------------------------------------------------------------
 PART 3: INVESTIGATE PRICE (brief task 2a)
---------------------------------------------------------------*/
proc sql noprint;
    select type into :ptype trimmed
    from dictionary.columns
    where libname='AIRBNB' and memname='LISTINGS_RAW' and upcase(name)='PRICE';
quit;

%macro make_audit;
    data airbnb.audit;
        set airbnb.listings_raw(rename=(price=price_orig));
        row_id=_n_;
        %if &ptype=char %then %do;
            price=input(compress(price_orig, '$,'), ?? best32.);
        %end;
        %else %do;
            price=price_orig;
        %end;
        price_ok=(price>0);
        if price_ok then log_price=log(price);
        established=(number_of_reviews>0);

        /* Probable price errors (judgment rules; review the printout below):
           - under $20 a night is implausibly low
           - over $1,000 for at most two guests is implausibly high
           - over $1,000 with a 28+ night minimum looks like a monthly rate */
        suspect_low=(price_ok and price<20);
        suspect_small=(price_ok and price>1000 and accommodates<=2);
        suspect_monthly=(price_ok and price>1000 and minimum_nights>=28);
        suspect=max(suspect_low, suspect_small, suspect_monthly);
    run;
%mend make_audit;

%make_audit;

title 'Price quality and sample attrition';
proc sql;
    select count(*) as Listings,
           sum(not price_ok) as No_valid_price,
           sum(price_ok and not established) as Valid_price_no_reviews,
           sum(price_ok and established) as Valid_price_reviewed,
           sum(price_ok and established and suspect) as Flagged_among_reviewed
    from airbnb.audit;
quit;

title 'Price distribution: dollars and natural log';
proc univariate data=airbnb.audit;
    var price log_price;
    histogram price log_price / normal;
    qqplot log_price / normal(mu=est sigma=est);
run;

proc sort data=airbnb.audit(where=(price_ok=1)) out=work.by_price_desc;
    by descending price;
run;

proc sort data=airbnb.audit(where=(price_ok=1)) out=work.by_price_asc;
    by price;
run;

title 'Outlier review: 15 highest nightly prices';
proc print data=work.by_price_desc(obs=15) noobs;
    var row_id price suspect room_type accommodates bedrooms minimum_nights
        number_of_reviews calculated_host_listings_count
        neighbourhood_cleansed name;
    format price dollar12.2 name $40.;
run;

title 'Outlier review: 15 lowest nightly prices';
proc print data=work.by_price_asc(obs=15) noobs;
    var row_id price suspect room_type accommodates bedrooms minimum_nights
        number_of_reviews calculated_host_listings_count
        neighbourhood_cleansed name;
    format price dollar12.2 name $40.;
run;

title 'Flagged listings by rule';
proc freq data=airbnb.audit(where=(price_ok=1));
    tables suspect_low suspect_small suspect_monthly suspect;
run;

title 'Missing values and summaries (listings with a valid price)';
proc means data=airbnb.audit(where=(price_ok=1)) n nmiss min median mean max;
    var accommodates bathrooms bedrooms beds minimum_nights maximum_nights
        availability_30 availability_60 availability_90 availability_365
        number_of_reviews reviews_per_month review_scores_rating
        review_scores_accuracy review_scores_cleanliness review_scores_checkin
        review_scores_communication review_scores_location review_scores_value
        calculated_host_listings_count latitude longitude;
run;

title 'Categorical frequencies';
proc freq data=airbnb.audit(where=(price_ok=1));
    tables room_type property_type neighbourhood_cleansed host_is_superhost
        instant_bookable host_response_time / missing;
run;

title 'Correlations among overlapping numeric predictors';
proc corr data=airbnb.audit(where=(price_ok=1)) nosimple;
    var accommodates bathrooms bedrooms beds availability_30 availability_60
        availability_90 availability_365 number_of_reviews reviews_per_month
        review_scores_rating review_scores_accuracy review_scores_cleanliness
        review_scores_checkin review_scores_communication review_scores_location
        review_scores_value;
run;
title;

/* Decision notes for the report:
   - Skewness before and after the log transform is in the PROC UNIVARIATE
     output. Model log price if the log transform removes the skew.
   - Capacity correlates highly with beds and bedrooms. Bedrooms also have
     more missing values, so keep capacity and drop beds and bedrooms.
   - Keep annual availability and the overall rating, not their overlapping
     alternatives. Skip fields that are entirely empty and price-derived
     fields (quotes, estimated revenue) to avoid leakage. */

/*---------------------------------------------------------------
 PART 4: CLEAN AND ENGINEER FEATURES BEFORE THE SPLIT (brief task 2b)
---------------------------------------------------------------*/
%macro make_prepared;
    /* Scope: valid price, at least one review, and (by default) not flagged. */
    data work.stage1;
        set airbnb.audit;
        where price_ok=1 and established=1
            %if &drop_suspect=1 %then %str(and suspect=0);
        ;
        bath_count=bathrooms;
        if missing(bath_count) then do;
            if index(lowcase(bathrooms_text), 'half')>0 then bath_count=0.5;
            else bath_count=input(scan(bathrooms_text, 1, ' '), ?? best32.);
        end;
    run;

    title 'Review: listings with 6 or more baths (check for data errors)';
    proc print data=work.stage1(where=(bath_count>=6)) noobs;
        var row_id price accommodates bedrooms bath_count bathrooms_text
            room_type name;
        format price dollar12.2 name $40.;
    run;

    title 'Missing counts before median replacement (reviewed, priced listings)';
    proc means data=work.stage1 n nmiss;
        var bath_count minimum_nights accommodates review_scores_rating
            availability_365 latitude longitude calculated_host_listings_count;
    run;
    title;

    /* Fewer than 5 percent of rows are missing on these two fields, which
       is inside the brief's guide for imputation. Median replacement here
       uses the whole pool before the split, which is a negligible leak for
       so few rows. */
    proc stdize data=work.stage1 out=work.stage2 reponly method=median;
        var bath_count minimum_nights;
    run;

    data airbnb.prepared;
        set work.stage2;
        length room_group property_group county_group $12;

        if accommodates>0 then log_capacity=log(accommodates);
        if minimum_nights>0 then log_min_nights=log(minimum_nights);
        log_reviews=log(1+number_of_reviews);
        log_host_count=log(1+calculated_host_listings_count);
        avail_year=availability_365/365;

        /* Squared terms centered at fixed constants (4 guests, 2 nights), so
           no sample average is estimated. There is no bathroom square: one
           10-bath listing drove it and it was not significant. */
        log_capacity_c2=(log_capacity-log(4))**2;
        log_min_nights_c2=(log_min_nights-log(2))**2;

        /* Distance in miles to the two downtown cores. */
        log_dist_mpls=log(1+geodist(latitude, longitude, 44.9778, -93.2650, 'M'));
        log_dist_stp=log(1+geodist(latitude, longitude, 44.9537, -93.0900, 'M'));

        superhost=(host_is_superhost='t');
        wifi=(index(lowcase(amenities), 'wifi')>0);
        parking=(index(lowcase(amenities), 'free parking')>0);
        aircon=(index(lowcase(amenities), 'air conditioning')>0);
        n_amen=countc(amenities, ',')+1;
        log_amen=log(max(n_amen, 1));

        if room_type='Entire home/apt' then room_group='Entire';
        else if room_type='Private room' then room_group='Private';
        else room_group='Other';

        select;
            when (index(lowcase(property_type), 'hotel')>0
                  or index(lowcase(property_type), 'resort')>0
                  or index(lowcase(property_type), 'bed and breakfast')>0)
                property_group='Hotel';
            when (index(lowcase(property_type), 'rental unit')>0
                  or index(lowcase(property_type), 'condo')>0
                  or index(lowcase(property_type), 'apartment')>0
                  or index(lowcase(property_type), 'loft')>0)
                property_group='Apartment';
            when (index(lowcase(property_type), 'guest')>0)
                property_group='Guest';
            when (index(lowcase(property_type), 'cabin')>0
                  or index(lowcase(property_type), 'cottage')>0)
                property_group='Cabin';
            when (index(lowcase(property_type), 'home')>0
                  or index(lowcase(property_type), 'townhouse')>0
                  or index(lowcase(property_type), 'bungalow')>0)
                property_group='House';
            otherwise property_group='Other';
        end;

        if neighbourhood_cleansed in ('Hennepin', 'Ramsey', 'Dakota', 'Washington', 'Anoka')
            then county_group=neighbourhood_cleansed;
        else county_group='Other';

        /* Reference levels: Entire, House, Hennepin. */
        room_private=(room_group='Private');
        room_other=(room_group='Other');
        prop_apt=(property_group='Apartment');
        prop_guest=(property_group='Guest');
        prop_cabin=(property_group='Cabin');
        prop_hotel=(property_group='Hotel');
        prop_other=(property_group='Other');
        co_ramsey=(county_group='Ramsey');
        co_dakota=(county_group='Dakota');
        co_wash=(county_group='Washington');
        co_anoka=(county_group='Anoka');
        co_other=(county_group='Other');

        if nmiss(of &xlin)>0 then delete;

        keep row_id host_id listing_url name price log_price suspect
             room_group property_group county_group wifi &xlin;
    run;
%mend make_prepared;

%make_prepared;

title 'Final modeling sample';
proc means data=airbnb.prepared n nmiss min median mean max;
    var price log_price;
run;

title 'Grouped categories and indicator balance';
proc freq data=airbnb.prepared;
    tables room_group property_group county_group wifi superhost parking aircon;
run;
title;

/* WIFI is not in the predictor list because almost every listing has it.
   Check the PROC FREQ output to confirm that claim for your file. */

/*---------------------------------------------------------------
 PART 5: TRAIN/TEST SPLIT (brief task 2c)
---------------------------------------------------------------*/
%make_split(in=airbnb.prepared, out=work.split_raw, rate=0.8, seed=&seed,
    mode=&split_type);
%label_split(in=work.split_raw, out=airbnb.model_all);

data airbnb.train airbnb.test;
    set airbnb.model_all;
    if sample='Train' then output airbnb.train;
    else output airbnb.test;
run;

title 'Split check';
proc freq data=airbnb.model_all;
    tables sample;
run;

title 'Price by sample';
proc means data=airbnb.model_all n mean median max;
    class sample;
    var price log_price;
run;

title 'Hosts that appear in both samples (0 when SPLIT_TYPE=HOST)';
proc sql;
    select count(*) as Hosts_in_both
    from (select distinct host_id from airbnb.train) as a
         inner join (select distinct host_id from airbnb.test) as b
         on a.host_id=b.host_id;
quit;
title;

/*---------------------------------------------------------------
 PART 6: MULTICOLLINEARITY AND PREDICTOR FORM (brief task 2b)
---------------------------------------------------------------*/
title 'VIF for the base predictors (training data)';
ods output ParameterEstimates=airbnb.vif;
proc reg data=airbnb.train plots=none;
    model log_price=&xbase / vif tol;
quit;
title;

/* Plot each continuous predictor against log price with linear, quadratic
   and loess fits. Visible curvature supports the squared terms. */
%macro predictor_plots;
    %local i v;
    %do i=1 %to %sysfunc(countw(&cont));
        %let v=%scan(&cont, &i);
        title "Log price versus &v (training data)";
        proc sgplot data=airbnb.train;
            scatter x=&v y=log_price / transparency=0.85;
            reg x=&v y=log_price / nomarkers legendlabel='Linear';
            reg x=&v y=log_price / nomarkers degree=2 legendlabel='Quadratic';
            loess x=&v y=log_price / nomarkers legendlabel='Loess';
        run;
    %end;
    title;
%mend predictor_plots;

%predictor_plots;

/* Decision notes: a VIF above about 5 to 10 means a predictor needs to be
   dropped or combined. The squared terms are not in the VIF run because
   they overlap with their own base term by construction. */

/*---------------------------------------------------------------
 PART 7: TUNE THE FOREST ON TRAINING DATA ONLY
---------------------------------------------------------------*/
%tune_forest(data=airbnb.train, codedir=&project);

/*---------------------------------------------------------------
 PART 8: FIT ALL MODELS AND SCORE THE COMMON HOLDOUT (brief tasks 2d, 2e, 2f)
---------------------------------------------------------------*/
title 'LASSO, tree and forest fitting';
%fit_models(data=airbnb.model_all, tag=main, codedir=&project, quiet=0);
title;

/* Keep the main-run tables in the permanent library. */
data airbnb.lasso_parms;
    set work.main_lasso_parms;
run;

data airbnb.forest_importance;
    set work.main_importance;
run;

data airbnb.metrics;
    set work.main_metrics;
run;

data airbnb.predictions;
    set work.main_err;
run;

title 'Model comparison: lower RMSE is better (Baseline predicts the training mean)';
proc print data=airbnb.metrics noobs;
run;

proc export data=airbnb.metrics outfile="&project/Airbnb_metrics_&runtag..csv"
        dbms=csv replace;
run;

proc sort data=airbnb.forest_importance out=work.imp_oob;
    by descending MSEOOB;
run;

title 'Forest variable importance: out-of-bag columns (use these, not the training columns)';
proc print data=work.imp_oob noobs;
    var Variable NRules MSEOOB AAEOOB;
run;
title;

/* Negative out-of-bag importance means the variable adds noise. Those
   variables are candidates to drop if the forest overfits. */

/* Reading the table:
   - RMSE_log is the modeled scale. RMSE_dollars and MAE_dollars use a
     smearing factor estimated on training residuals.
   - MedAE_dollars_naive uses exp(prediction) with no smearing factor.
   - The forest fits its own training data closely, so its training-based
     smearing factor is the least reliable. Lean on RMSE_log and
     MedAE_dollars_naive when comparing the forest in dollars. */

/*---------------------------------------------------------------
 PART 9: LASSO INTERPRETATION
---------------------------------------------------------------*/
title 'LASSO coefficients and how to read each one (shrunken toward zero)';
data work.lasso_eff;
    set airbnb.lasso_parms;
    where upcase(Parameter) ne 'INTERCEPT';
    length reading $42;
    pct=.;
    if Parameter in ('superhost','parking','aircon','room_private','room_other',
            'prop_apt','prop_guest','prop_cabin','prop_hotel','prop_other',
            'co_ramsey','co_dakota','co_wash','co_anoka','co_other') then do;
        reading='percent difference from reference level';
        pct=(exp(Estimate)-1)*100;
    end;
    else if Parameter in ('bath_count','avail_year','review_scores_rating') then do;
        reading='percent change per 1-unit increase';
        pct=(exp(Estimate)-1)*100;
    end;
    else if Parameter in ('log_capacity','log_min_nights','log_reviews',
            'log_host_count','log_amen','log_dist_mpls','log_dist_stp') then
        reading='elasticity (percent per 1 percent change)';
    else reading='curvature term (no standalone reading)';
    format pct 8.1;
run;

proc print data=work.lasso_eff noobs;
    var Parameter Estimate pct reading;
run;

/* Capacity and minimum nights have squared terms, so their elasticity
   changes with the level. Evaluate it at typical values. */
proc transpose data=airbnb.lasso_parms out=work.p_wide(drop=_name_);
    id Parameter;
    var Estimate;
run;

data work.elast_capacity;
    set work.p_wide;
    do guests=2, 4, 8, 12;
        elasticity=coalesce(log_capacity,0)
            +2*coalesce(log_capacity_c2,0)*(log(guests)-log(4));
        output;
    end;
    keep guests elasticity;
    format elasticity 8.3;
run;

data work.elast_minnights;
    set work.p_wide;
    do nights=1, 2, 7, 30;
        elasticity=coalesce(log_min_nights,0)
            +2*coalesce(log_min_nights_c2,0)*(log(nights)-log(2));
        output;
    end;
    keep nights elasticity;
    format elasticity 8.3;
run;

title 'Capacity elasticity at typical group sizes';
proc print data=work.elast_capacity noobs;
run;

title 'Minimum-stay elasticity at typical stays';
proc print data=work.elast_minnights noobs;
run;
title;

/*---------------------------------------------------------------
 PART 10: REGRESSION ASSUMPTIONS ON THE SELECTED LASSO MODEL (brief task 2d-i)
 Refit the selected terms by least squares on the training data for
 diagnostics. _GLSIND holds the terms the last GLMSELECT run selected.
---------------------------------------------------------------*/
%let sel=%sysfunc(tranwrd(&_glsind, Intercept, ));
%put NOTE: Terms selected by the LASSO: &sel;

proc sql noprint;
    select count(*) into :ntr trimmed from airbnb.train;
quit;

title 'Post-LASSO least squares with residual diagnostics (training data)';
proc reg data=airbnb.train plots=diagnostics;
    model log_price=&sel / vif;
    output out=work.ols_out p=pred r=resid student=rstud cookd=cooksd;
quit;

title 'Standard errors clustered by host (training data)';
ods output ParameterEstimates=work.ols_clustered;
proc surveyreg data=airbnb.train;
    cluster host_id;
    model log_price=&sel / solution clparm;
run;
title;

title 'Residuals versus fitted log price';
proc sgplot data=work.ols_out;
    scatter x=pred y=resid / transparency=0.85;
    loess x=pred y=resid / nomarkers;
    refline 0 / axis=y;
run;

title 'Residual distribution';
proc univariate data=work.ols_out normal;
    var resid;
    histogram resid / normal;
    qqplot resid / normal(mu=est sigma=est);
run;

data work.bp;
    set work.ols_out;
    resid2=resid**2;
    pred_sq=pred**2;
run;

title 'Variance check: squared residuals regressed on fitted values and their square';
proc reg data=work.bp plots=none;
    model resid2=pred pred_sq;
quit;

proc rank data=work.ols_out out=work.resid_groups groups=5;
    var pred;
    ranks fitted_group;
run;

title 'Residual spread across fitted-value quintiles';
proc means data=work.resid_groups n mean std;
    class fitted_group;
    var resid;
run;

proc sort data=work.ols_out(where=(cooksd>4/&ntr)) out=work.influential;
    by descending cooksd;
run;

title 'Influential training listings (Cook D above 4/n), largest first';
proc print data=work.influential(obs=15) noobs;
    var row_id price pred cooksd rstud;
run;
title;

/*---------------------------------------------------------------
 PART 11: REPEATED SPLITS
---------------------------------------------------------------*/
%repeat_splits(n=&reps);

data airbnb.repeat_metrics;
    set work.rep_all_metrics;
run;

title "Test metrics across &reps repeated &split_type splits";
proc means data=airbnb.repeat_metrics(where=(sample='Test')) n mean std min max maxdec=4;
    class model;
    var RMSE_log RMSE_dollars MAE_dollars R2_log;
run;
title;

%paired(var=RMSE_log);
%paired(var=MAE_dollars);
%paired(var=RMSE_dollars);

proc export data=airbnb.repeat_metrics
        outfile="&project/Airbnb_repeat_metrics_&runtag..csv" dbms=csv replace;
run;

%compare_runs;

title;
footnote;
ods html5(id=proj) close;
